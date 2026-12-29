"""Truy xuất đoạn video đa phương thức theo cửa sổ thời gian (`sir.search`).

Luồng xử lý:
1. Tách truy vấn đơn hoặc chuỗi `k >= 2` sự kiện có thứ tự thời gian; khôi phục dấu nếu truy vấn không dấu.
2. Tính điểm trên từng kênh: tích vô hướng `mmap` khung hình (`SigLIP 2`), BM25 FTS5 trên lời nói/chữ
   kèm vùng đệm ngữ cảnh `±4s`, và nhúng ngữ nghĩa câu thoại (`text_vectors.f32.npy`).
3. Hợp nhất hạng RRF có trọng số theo dấu hiệu câu hỏi và điểm lân cận `±1` bước cửa sổ.
4. Kết hợp chuỗi sự kiện bằng quy hoạch động tuyến tính `O(k·T)` và cắt biên theo cảnh `PySceneDetect`.
5. Khử trùng `tIoU > 0.7` trong cùng video và xét ngưỡng từ chối truy vấn không có đáp án (`ABSTAIN`).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
import json
import re
import sqlite3
import statistics
import time
from typing import Any

import numpy as np

from sir.contracts import (
    ABCompareRequest,
    ABCompareResponse,
    ChannelVote,
    DiagnosticReason,
    EvidenceItem,
    ExperimentConfig,
    FilmstripFrame,
    RefineRequest,
    SandboxOverrides,
    SearchHit,
    SearchResponse,
    SimilarFrameHit,
    StageTimings,
)
from sir.bilingual import (
    detect_query_language,
    expand_english_fts_variants,
    translate_en_to_vi_offline,
    translate_vi_to_en_offline,
)
from sir.diacritics import restore_clauses
from sir.encoders import (
    QueryEncoderProtocol,
    TextSemanticEncoderProtocol,
    decode_base64_image,
    l2_normalize_rows,
)
from sir.reranker import build_candidate_feature_vector, get_cached_reranker
from sir.storage import IndexStore, WindowSpec
from sir.visual_scenes import CaptionSpans, VisualScene, visual_scenes
from sir.vietnamese import (
    build_fts5_or_query,
    extract_content_syllables,
    extract_number_or_code_tokens,
    fold_vietnamese_ascii,
    infer_query_context_weights,
    parse_ordered_clauses,
    semantic_query_text,
)


def compute_tiou(s1: int, e1: int, s2: int, e2: int) -> float:
    """Tính độ trùng khớp thời gian `tIoU` trên hai khoảng nửa mở `[s1, e1)` và `[s2, e2)`."""
    if e1 <= s1 or e2 <= s2:
        return 0.0
    inter = max(0, min(e1, e2) - max(s1, s2))
    if inter == 0:
        return 0.0
    union = (e1 - s1) + (e2 - s2) - inter
    return float(inter / union) if union > 0 else 0.0


def apply_sandbox_overrides(
    base_cfg: ExperimentConfig, overrides: SandboxOverrides | None
) -> ExperimentConfig:
    """Tạo bản sao cấu hình có ghi đè tham số thử nghiệm nóng mà không sửa tệp YAML gốc."""
    if overrides is None:
        return base_cfg
    patch = {k: v for k, v in overrides.model_dump().items() if v is not None}
    if not patch:
        return base_cfg
    patch["config_id"] = f"{base_cfg.config_id}*"
    return base_cfg.model_copy(update=patch)


def _compact_display_evidences(evs: list[EvidenceItem], max_items: int = 6) -> list[EvidenceItem]:
    """Gộp thẻ `ASR` (BM25) và `ASR_SEM` (ngữ nghĩa) trùng cùng một đoạn thoại `(at_ms, end_ms)`
    thành `ASR+SEM` để thẻ kết quả trên UI không in lặp 2 lần cùng một đoạn văn dài.
    """
    merged: list[EvidenceItem] = []
    speech_idx_by_span: dict[tuple[int, int | None, bool], int] = {}

    for ev in evs:
        if ev.kind in ("ASR", "ASR_SEM"):
            span_key = (ev.at_ms, ev.end_ms, ev.in_halo)
            if span_key in speech_idx_by_span:
                idx = speech_idx_by_span[span_key]
                prev = merged[idx]
                if prev.kind != ev.kind:
                    merged[idx] = EvidenceItem(
                        kind="ASR+SEM",
                        at_ms=prev.at_ms,
                        end_ms=prev.end_ms,
                        raw_score=round(max(prev.raw_score, ev.raw_score), 4),
                        snippet=prev.snippet or ev.snippet,
                        in_halo=prev.in_halo,
                    )
                continue
            speech_idx_by_span[span_key] = len(merged)
        merged.append(ev)
    return merged[:max_items]


@dataclass
class WindowCandidate:
    win: WindowSpec
    rrf_score: float = 0.0
    raw_salience: float = 0.0
    anchor_ms: int = 0
    anchor_frame_id: int | None = None
    best_image_cos: float = -1.0
    best_lexical_cov: float = 0.0
    # Chỉ ghim mốc khi chính cụm chữ/lời nằm trong cửa sổ, không dùng bằng chứng ở vành đai.
    text_anchor: EvidenceItem | None = None
    multi_card_ocr: bool = False
    scene: VisualScene | None = None
    anchor_strength: float = 0.0
    semantic_salience: float = 0.0
    speech_corrob: float = 0.0
    evidences: list[EvidenceItem] = field(default_factory=list)
    votes: list[ChannelVote] = field(default_factory=list)


@dataclass
class _RawHitCandidate:
    vid: str
    start_ms: int
    end_ms: int
    score: float
    anchors_ms: list[int]
    anchor_frame_id: int | None
    best_image_cos: float
    best_lexical_cov: float
    passes_channel_floor: bool
    evidences: list[EvidenceItem]
    votes: list[ChannelVote] = field(default_factory=list)
    features: np.ndarray | None = None


def _is_noisy_asr_for_sem(text: str) -> bool:
    """Loại các mảnh ASR 1 từ vô nghĩa (vd 'ha.') hoặc lặp dấu chấm của Whisper khỏi nhánh ngữ nghĩa."""
    s = " ".join(text.split()).strip()
    if len(s) < 6:
        return True
    words = [w for w in re.findall(r"[A-Za-zÀ-ỹđĐ]+", s) if len(w) >= 2]
    if len(words) < 2:
        return True
    if s.count(".") >= 4 and len(s) < 90:
        return True
    return False


def _cand_passes_channel_floor(
    cand: WindowCandidate, cfg: ExperimentConfig, *, min_image_cosine: float | None = None
) -> bool:
    img_floor = cfg.min_image_cosine if min_image_cosine is None else min_image_cosine
    if cfg.enable_image and cand.best_image_cos >= img_floor:
        return True
    if (cfg.enable_asr or cfg.enable_ocr) and cand.best_lexical_cov >= cfg.min_lexical_coverage:
        return True
    if cfg.enable_asr and cfg.enable_hybrid_asr and cand.semantic_salience >= 0.55:
        return True
    return False


@dataclass
class _LexicalMatch:
    vid: str
    start_ms: int
    end_ms: int
    score: float
    tokens: set[str]
    lines: list[str]
    bbox: list[float] | None
    is_chain: bool = False


def _lexical_matches(rows: list[sqlite3.Row], combine_boxes: bool) -> list[_LexicalMatch]:
    """Gộp các hộp OCR khớp trên cùng khung. Không cộng dồn BM25 khi chữ bị lặp."""
    matches: dict[tuple, _LexicalMatch] = {}
    for row in rows:
        key = (row["vid"], row["start_ms"], row["end_ms"]) if combine_boxes else (row["id"],)
        score = max(1e-6, float(row["bm25_pos"])) / max(1, row["window_coverage"])
        match = matches.get(key)
        if match is None:
            match = _LexicalMatch(
                row["vid"], row["start_ms"], row["end_ms"], score, set(), [],
                json.loads(row["bbox_json"]) if row["bbox_json"] else None,
            )
            matches[key] = match
        else:
            # Một hộp bao đơn lẻ không còn mô tả toàn bộ phần chữ hiển thị.
            match.bbox = None
            match.score = max(match.score, score)
        match.tokens.update(row["tokens_ascii"].split())
        if row["raw_text"] not in match.lines:
            match.lines.append(row["raw_text"])
    return list(matches.values())


def _chain_complementary_matches(
    base_matches: list[_LexicalMatch],
    *,
    content_set: set[str],
    bigrams: set[str],
    query_terms: set[str],
    req_nums: set[str],
    max_gap_ms: int,
    max_span_ms: int,
) -> list[_LexicalMatch]:
    """Ghép các thẻ phụ đề OCR hoặc mảnh VAD ngắn kế tiếp khi hai mảnh đều mang cặp từ riêng bổ sung nhau."""
    by_vid: dict[str, list[_LexicalMatch]] = {}
    for m in base_matches:
        n_unigrams = sum(1 for tok in m.tokens if "_" not in tok)
        if n_unigrams < 5:
            continue
        if len(content_set & m.tokens) >= 2 and (bigrams & m.tokens):
            by_vid.setdefault(m.vid, []).append(m)

    chained: list[_LexicalMatch] = []
    for vid, items in by_vid.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda x: (x.start_ms, x.end_ms))
        seen_spans: set[tuple[int, int]] = set()
        for i, head in enumerate(items):
            head_q = query_terms & head.tokens
            if i > 0 and head_q == (query_terms & items[i - 1].tokens) and head.start_ms <= items[i - 1].end_ms + 500:
                continue
            head_nums = req_nums & set(extract_number_or_code_tokens(" ".join(head.lines)))
            cur_s, cur_e = head.start_ms, head.end_ms
            last_card_q = query_terms & head.tokens
            last_card_score = head.score
            prior_score_sum = 0.0
            cur_tokens = set(head.tokens)
            cur_lines = list(head.lines)
            cur_nums = set(head_nums)
            n_distinct_cards = 1
            for nxt in items[i + 1 :]:
                if nxt.start_ms < cur_s:
                    continue
                if nxt.start_ms - cur_e > max_gap_ms:
                    break
                cand_end = max(cur_e, nxt.end_ms)
                if cand_end - cur_s > max_span_ms:
                    continue
                nxt_q = query_terms & nxt.tokens
                # Khung tiếp diễn của cùng thẻ phụ đề vừa ghép: kéo dài biên thời gian và lấy điểm khung cao nhất
                if nxt_q == last_card_q and nxt.start_ms <= cur_e + 500:
                    cur_e = cand_end
                    last_card_score = max(last_card_score, nxt.score)
                    cur_tokens.update(nxt.tokens)
                    continue
                if len(req_nums) >= 2:
                    nxt_nums = req_nums & set(extract_number_or_code_tokens(" ".join(nxt.lines)))
                    if cur_nums and nxt_nums and cur_nums != nxt_nums and len(cur_nums) < len(req_nums) and len(nxt_nums) < len(req_nums):
                        continue
                cur_q = query_terms & cur_tokens
                new_q = nxt_q - cur_q
                prior_unique_q = cur_q - nxt_q
                if len(new_q & content_set) < 2 or not (new_q & bigrams):
                    continue
                if len(prior_unique_q & content_set) < 2 or not (prior_unique_q & bigrams):
                    continue
                added_ratio = len(new_q) / max(1, len(nxt_q))
                prior_score_sum += last_card_score
                last_card_q = nxt_q
                last_card_score = nxt.score * added_ratio
                cur_e = cand_end
                cur_tokens.update(nxt.tokens)
                if len(req_nums) >= 2:
                    cur_nums.update(req_nums & set(extract_number_or_code_tokens(" ".join(nxt.lines))))
                for ln in nxt.lines:
                    if ln not in cur_lines:
                        cur_lines.append(ln)
                n_distinct_cards += 1
            total_score = prior_score_sum + last_card_score
            if n_distinct_cards >= 2 and (cur_s, cur_e) not in seen_spans:
                seen_spans.add((cur_s, cur_e))
                chained.append(
                    _LexicalMatch(
                        vid=vid,
                        start_ms=cur_s,
                        end_ms=cur_e,
                        score=total_score,
                        tokens=cur_tokens,
                        lines=cur_lines,
                        bbox=None,
                        is_chain=True,
                    )
                )
    return base_matches + chained


def _build_filmstrip(
    store: IndexStore, vid: str, anchor_ms: int, halo_ms: int = 4000
) -> tuple[str, int | None, list[FilmstripFrame]]:
    """Tạo dải phim ngữ cảnh Trước (`-4s`) - Neo chính - Sau (`+4s`) tốn 0 MB VRAM."""
    frames = store.frames_by_vid.get(vid, [])
    if not frames:
        return "", None, []

    def _nearest(target_ms: int) -> tuple[int, int, str]:
        return min(frames, key=lambda f: abs(f[1] - target_ms))

    anchor_f = _nearest(anchor_ms)
    before_f = _nearest(max(0, anchor_ms - max(1000, halo_ms)))
    after_f = _nearest(min(store.videos[vid].duration_ms, anchor_ms + max(1000, halo_ms)))

    def _thumb_url(rel: str) -> str:
        clean = rel.lstrip("/")
        return f"/thumb/{store.version}/{clean}"

    strip: list[FilmstripFrame] = []
    if before_f[0] != anchor_f[0]:
        strip.append(
            FilmstripFrame(
                frame_id=before_f[0],
                pts_ms=before_f[1],
                role="before",
                thumb=_thumb_url(before_f[2]),
            )
        )
    strip.append(
        FilmstripFrame(
            frame_id=anchor_f[0],
            pts_ms=anchor_f[1],
            role="anchor",
            thumb=_thumb_url(anchor_f[2]),
        )
    )
    if after_f[0] != anchor_f[0]:
        strip.append(
            FilmstripFrame(
                frame_id=after_f[0],
                pts_ms=after_f[1],
                role="after",
                thumb=_thumb_url(after_f[2]),
            )
        )
    return _thumb_url(anchor_f[2]), anchor_f[0], strip


def _score_clause_windows(
    store: IndexStore,
    clause: str,
    cfg: ExperimentConfig,
    image_encoder: QueryEncoderProtocol | None,
    text_encoder: TextSemanticEncoderProtocol | None = None,
    override_qvec: np.ndarray | None = None,
    restrict_vids: set[str] | None = None,
    timings_acc: list[float] | None = None,  # [image_ms, fts5_ms, hybrid_ms]
    encoder_clause: str | None = None,
    text_encoder_clause: str | None = None,
    fts_clause_alt: str | None = None,
    query_lang: str = "vi",
    adjust_vector: Callable[[np.ndarray], np.ndarray] | None = None,
    caption_spans: dict[str, CaptionSpans] | None = None,
) -> tuple[dict[int, WindowCandidate], dict[int, float], dict[str, float]]:
    """Chấm điểm độc lập 1 vế truy vấn trên tất cả kênh đang bật và gộp RRF kèm giải phẫu phiếu."""
    win_lookup: dict[int, WindowSpec] = {
        w.win_id: w for w in store.windows if (not restrict_vids or w.vid in restrict_vids)
    }
    candidates: dict[int, WindowCandidate] = {}
    frame_cos_map: dict[int, float] = {}

    def _ensure_cand(w: WindowSpec) -> WindowCandidate:
        cand = candidates.get(w.win_id)
        if cand is None:
            cand = WindowCandidate(
                win=w,
                anchor_ms=(w.start_ms + w.end_ms) // 2,
            )
            candidates[w.win_id] = cand
        return cand

    if cfg.adaptive_query_weights:
        prof = infer_query_context_weights(
            encoder_clause or clause,
            base_image=cfg.alpha_image,
            base_asr=cfg.alpha_asr,
            base_ocr=cfg.alpha_ocr,
        )
        alpha_img, alpha_asr, alpha_ocr = prof.alpha_image, prof.alpha_asr, prof.alpha_ocr
    else:
        alpha_img, alpha_asr, alpha_ocr = cfg.alpha_image, cfg.alpha_asr, cfg.alpha_ocr

    eff_weights = {
        "image": round(alpha_img if cfg.enable_image else 0.0, 3),
        "asr": round(alpha_asr if cfg.enable_asr else 0.0, 3),
        "ocr": round(alpha_ocr if cfg.enable_ocr else 0.0, 3),
        "asr_sem": round(cfg.alpha_asr_sem if (cfg.enable_asr and cfg.enable_hybrid_asr) else 0.0, 3),
    }

    content_ascii = [fold_vietnamese_ascii(t) for t in extract_content_syllables(clause)]
    content_set = set(content_ascii)
    bigrams = {f"{a}_{b}" for a, b in zip(content_ascii, content_ascii[1:])}
    query_terms = content_set | bigrams

    # Kênh hình ảnh (SigLIP 2 mmap dot product)
    t_img0 = time.perf_counter()
    if cfg.enable_image and store.vectors.shape[0] > 0:
        if override_qvec is not None:
            qvec = l2_normalize_rows(override_qvec)
        else:
            if image_encoder is None:
                raise RuntimeError("Cấu hình bật nhánh ảnh nhưng chưa gắn image_encoder")
            qvec = l2_normalize_rows(image_encoder.encode_query(encoder_clause or clause))
        if adjust_vector is not None:
            qvec = adjust_vector(qvec)
        sims = np.asarray(store.vectors @ qvec, dtype=np.float32)

        img_win_scores: list[tuple[float, int, int, int]] = []
        for vid, w_list in store.windows_by_vid.items():
            if restrict_vids and vid not in restrict_vids:
                continue
            v_frames = store.frames_by_vid.get(vid, [])
            for fid, _, _ in v_frames:
                frame_cos_map[fid] = float(sims[fid])
            for w in w_list:
                in_win = [
                    (float(sims[fid]), fid, pts)
                    for (fid, pts, _) in v_frames
                    if w.start_ms <= pts < w.end_ms
                ]
                if not in_win and v_frames:
                    mid = (w.start_ms + w.end_ms) // 2
                    fid, pts, _ = min(v_frames, key=lambda x: abs(x[1] - mid))
                    in_win = [(float(sims[fid]), fid, pts)]
                if in_win:
                    best_cos, best_fid, best_pts = max(in_win, key=lambda x: (x[0], -x[2]))
                    img_win_scores.append((best_cos, w.win_id, best_fid, best_pts))

        if img_win_scores:
            all_cos_vals = [x[0] for x in img_win_scores]
            img_med = float(statistics.median(all_cos_vals))
            img_max = max(all_cos_vals)
            cos_span = img_max - img_med

            img_win_scores.sort(key=lambda x: (-x[0], x[1]))
            # Hai cửa sổ có cùng đỉnh ảnh phải có cùng hạng để DP phân xử bằng khoảng cách.
            for position, (best_cos, win_id, best_fid, best_pts) in enumerate(
                img_win_scores[: cfg.top_windows_per_channel], start=1
            ):
                if not cfg.adaptive_query_weights or position == 1 or best_cos != img_win_scores[position - 2][0]:
                    rank_idx = position
                if cos_span > 1e-5 and best_cos <= img_med:
                    continue
                rel_sal = (
                    (best_cos - img_med) / cos_span
                    if cos_span > 1e-5
                    else (1.0 if best_cos > 0 else 0.0)
                )
                weight = alpha_img * rel_sal if cfg.adaptive_query_weights else alpha_img
                if weight <= 0:
                    continue
                contrib = weight / (cfg.rrf_k + rank_idx)
                cand = _ensure_cand(win_lookup[win_id])
                cand.rrf_score += contrib
                cand.raw_salience = max(cand.raw_salience, float(rel_sal))
                cand.best_image_cos = max(cand.best_image_cos, best_cos)
                cand.anchor_ms = best_pts
                cand.anchor_frame_id = best_fid
                cand.votes.append(
                    ChannelVote(
                        channel="image",
                        rank=rank_idx,
                        raw_score=round(best_cos, 4),
                        alpha=round(weight, 3),
                        rrf_score=round(contrib, 5),
                    )
                )
                cand.evidences.append(
                    EvidenceItem(
                        kind="image",
                        at_ms=best_pts,
                        raw_score=round(best_cos, 4),
                        snippet=clause,
                    )
                )
    if timings_acc is not None:
        timings_acc[0] += (time.perf_counter() - t_img0) * 1000.0

    # Kênh lời nói (ASR) và chữ trên hình (OCR) qua FTS5 + vùng đệm ±4s
    t_fts0 = time.perf_counter()
    fts_variants: list[tuple[str, str, set[str], set[str], set[str], bool]] = []
    primary_fts = build_fts5_or_query(clause)
    if primary_fts:
        fts_variants.append((clause, primary_fts, content_set, bigrams, query_terms, False))
    if fts_clause_alt and fts_clause_alt.strip() and fts_clause_alt.strip() != clause.strip():
        alt_fts = build_fts5_or_query(fts_clause_alt)
        if alt_fts:
            alt_ascii = [fold_vietnamese_ascii(t) for t in extract_content_syllables(fts_clause_alt)]
            alt_cs = set(alt_ascii)
            alt_bg = {f"{a}_{b}" for a, b in zip(alt_ascii, alt_ascii[1:])}
            # Dùng unigram cho mẫu số độ phủ để không phạt từ khóa dịch rời nhau
            fts_variants.append((fts_clause_alt, alt_fts, alt_cs, alt_bg, alt_cs, True))

    has_indexed_captions = int(store.manifest.get("counts", {}).get("caption", 0) or 0) > 0
    enable_caption_channel = has_indexed_captions and cfg.enable_image and (cfg.enable_asr or cfg.enable_ocr)
    # Với câu hỏi thiên lời thoại hoặc chữ trên hình, hạ kênh mô tả cảnh VLM xuống vai trò phụ trợ
    caption_ctx_scale = 0.25 if (alpha_asr >= 2.0 or alpha_ocr >= 2.0) else 1.0

    if fts_variants and (cfg.enable_asr or cfg.enable_ocr or enable_caption_channel):
        conn = store.connect_ro()
        try:
            fts_channels: list[tuple[str, float]] = [("ASR", alpha_asr), ("OCR", alpha_ocr)]
            if enable_caption_channel:
                fts_channels.append(("CAPTION", min(0.45, alpha_img * 0.22) * caption_ctx_scale))
            for kind, alpha_ch in fts_channels:
                if kind == "ASR" and not cfg.enable_asr:
                    continue
                if kind == "OCR" and not cfg.enable_ocr:
                    continue

                if alpha_ch <= 0:
                    continue
                win_best: dict[int, tuple[float, _LexicalMatch, bool, float, float, set[str], set[str], bool]] = {}
                adaptive = cfg.adaptive_query_weights
                for var_clause, var_expr, var_cs, var_bg, var_qt, is_alt_var in fts_variants:
                    rows = conn.execute(
                        """
                        SELECT e.id, e.vid, e.start_ms, e.end_ms, e.raw_text, e.tokens_ascii,
                               e.bbox_json, e.window_coverage,
                               -bm25(evidence_fts, 2.0, 1.0) AS bm25_pos
                        FROM evidence_fts
                        JOIN evidence e ON e.id = evidence_fts.rowid
                        WHERE evidence_fts MATCH ? AND e.kind = ?
                        ORDER BY bm25_pos DESC, e.id
                        LIMIT 200
                        """,
                        (var_expr, kind),
                    ).fetchall()

                    if kind == "OCR" and caption_spans is not None:
                        for row in rows:
                            for pair in var_bg.intersection(row["tokens_ascii"].split()):
                                by_pair = caption_spans.setdefault(row["vid"], {})
                                by_pair.setdefault(pair, []).append((row["start_ms"], row["end_ms"]))

                    lex_list = _lexical_matches(rows, combine_boxes=adaptive and kind == "OCR")
                    if adaptive and len(var_cs) >= 6:
                        lex_list = _chain_complementary_matches(
                            lex_list,
                            content_set=var_cs,
                            bigrams=var_bg,
                            query_terms=var_qt,
                            req_nums=set(extract_number_or_code_tokens(var_clause)),
                            max_gap_ms=4500 if kind == "OCR" else 1200,
                            max_span_ms=14500 if kind == "OCR" else cfg.window_ms,
                        )
                    for match in lex_list:
                        vid = match.vid
                        if restrict_vids and vid not in restrict_vids:
                            continue
                        ev_s, ev_e = match.start_ms, match.end_ms
                        terms = var_qt if adaptive else var_cs
                        lex_cov = len(terms & match.tokens) / max(1, len(terms))
                        if kind == "CAPTION" and (lex_cov < 0.30 or len(var_cs & match.tokens) < 2):
                            continue

                        for w in store.windows_by_vid.get(vid, []):
                            core_overlap = min(w.end_ms, ev_e) > max(w.start_ms, ev_s)
                            halo_overlap = (
                                kind != "CAPTION"
                                and cfg.halo_ms > 0
                                and not core_overlap
                                and min(w.end_ms + cfg.halo_ms, ev_e)
                                > max(w.start_ms - cfg.halo_ms, ev_s)
                            )
                            if not core_overlap and not halo_overlap:
                                continue
                            overlap = max(0, min(w.end_ms, ev_e) - max(w.start_ms, ev_s))
                            portion = overlap / min(ev_e - ev_s, w.end_ms - w.start_ms)
                            support = portion if core_overlap else cfg.halo_weight
                            eff_score = match.score * (1.0 if core_overlap else cfg.halo_weight)
                            if adaptive:
                                eff_score = match.score * support * lex_cov
                            if eff_score <= 0:
                                continue
                            prev = win_best.get(w.win_id)
                            if prev is None or eff_score > prev[0]:
                                win_best[w.win_id] = (
                                    eff_score, match, not core_overlap, lex_cov, support, var_cs, var_bg, is_alt_var
                                )

                ranked_wins = sorted(win_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
                peak_eff = ranked_wins[0][1][0] if ranked_wins else 1.0
                for rank_idx, (win_id, (eff_score, match, in_halo, lex_cov, support, var_cs, var_bg, is_alt_var)) in enumerate(
                    ranked_wins[: cfg.top_windows_per_channel], start=1
                ):
                    w = win_lookup[win_id]
                    # RRF đơn thuần cho một âm tiết trùng tình cờ gần bằng cả câu khớp.
                    # Nhánh thích ứng ưu tiên cụm khớp rõ và nằm trọn trong cửa sổ.
                    weight = alpha_ch
                    if adaptive:
                        if kind == "CAPTION":
                            weight *= support * lex_cov
                        else:
                            weight *= support * lex_cov * (1 + 2 * lex_cov)
                    contrib = weight / (cfg.rrf_k + rank_idx)
                    cand = _ensure_cand(w)
                    cand.rrf_score += contrib
                    if kind != "CAPTION":
                        cand.raw_salience = max(
                            cand.raw_salience,
                            float((eff_score / max(1e-6, peak_eff)) * max(0.2, lex_cov)),
                        )
                        cand.best_lexical_cov = max(cand.best_lexical_cov, lex_cov)
                    snippet = " · ".join(match.lines)
                    ev_s, ev_e = match.start_ms, match.end_ms
                    ev = EvidenceItem(
                        kind=kind, at_ms=ev_s, end_ms=ev_e, raw_score=round(eff_score, 4),
                        snippet=snippet, bbox=match.bbox, in_halo=in_halo,
                    )
                    if not in_halo:
                        midpoint = (ev_s + ev_e) // 2
                        if cand.best_image_cos < 0:
                            cand.anchor_ms = max(w.start_ms, min(w.end_ms - 1, midpoint))
                        anchor_in_win = (w.start_ms <= midpoint < w.end_ms) or (
                            match.is_chain and support >= 0.5
                        )
                        anchor_ok = (
                            (len(var_cs & match.tokens) >= 2 and lex_cov >= 0.5)
                            if is_alt_var
                            else (lex_cov >= 0.5 and len(var_cs & match.tokens) >= 3 and bool(var_bg & match.tokens))
                        )
                        if kind != "CAPTION" and adaptive and anchor_ok and anchor_in_win and weight > cand.anchor_strength:
                            cand.text_anchor = ev
                            cand.multi_card_ocr = bool(kind == "OCR" and match.is_chain)
                            cand.anchor_strength = weight
                    cand.votes.append(
                        ChannelVote(
                            channel=kind,
                            rank=rank_idx,
                            raw_score=round(eff_score, 4),
                            alpha=round(weight, 3),
                            rrf_score=round(contrib, 5),
                            in_halo=in_halo,
                        )
                    )
                    cand.evidences.append(ev)
        finally:
            conn.close()
    if timings_acc is not None:
        timings_acc[1] += (time.perf_counter() - t_fts0) * 1000.0

    # Nhánh ngữ nghĩa câu thoại (`text_vectors.f32.npy`) cho câu hỏi diễn đạt lại
    t_sem0 = time.perf_counter()
    if (
        cfg.enable_asr
        and cfg.enable_hybrid_asr
        and cfg.alpha_asr_sem > 0
        and store.text_vectors is not None
        and store.text_evidence_ids is not None
        and store.text_vectors.shape[0] > 0
        and text_encoder is not None
    ):
        sem_text = text_encoder_clause or encoder_clause or clause
        try:
            enc_q = text_encoder.encode_texts([sem_text], is_query=True)[0]  # type: ignore[call-arg]
        except TypeError:
            enc_q = text_encoder.encode_texts([sem_text])[0]
        tq = l2_normalize_rows(enc_q)
        tsims = np.asarray(store.text_vectors @ tq, dtype=np.float32)
        # Tách riêng phân phối cosine của ASR và VLM CAPTION ngay cả khi tắt kênh CAPTION (A2/B1)
        # để CAPTION không bao giờ làm lệch sem_med/sem_span hoặc chiếm top_idx của ASR.
        n_asr_manifest = int(store.manifest.get("counts", {}).get("asr", 0) or 0)
        n_cap_manifest = int(store.manifest.get("counts", {}).get("caption", 0) or 0)
        has_appended_caps = (
            n_cap_manifest > 0
            and tsims.shape[0] == n_asr_manifest + n_cap_manifest
        )
        if has_appended_caps:
            asr_sims = tsims[:n_asr_manifest]
            cap_sims = tsims[n_asr_manifest:]
            sem_med = float(np.median(asr_sims)) if asr_sims.size > 0 else 0.0
            sem_span = (float(asr_sims.max()) - sem_med) if asr_sims.size > 0 else 0.0
            top_asr_idx = np.argsort(-asr_sims)[: min(80, asr_sims.shape[0])] if asr_sims.size > 0 else np.array([], dtype=np.int64)
            cap_med = float(np.median(cap_sims)) if cap_sims.size > 0 else 0.0
            cap_span = (float(cap_sims.max()) - cap_med) if cap_sims.size > 0 else 0.0
            if enable_caption_channel and cap_sims.size > 0:
                top_cap_idx = n_asr_manifest + np.argsort(-cap_sims)[: min(40, cap_sims.shape[0])]
                top_idx = np.concatenate([top_asr_idx, top_cap_idx])
            else:
                top_idx = top_asr_idx
        else:
            sem_med = float(np.median(tsims))
            sem_span = float(tsims.max()) - sem_med
            cap_med, cap_span = sem_med, sem_span
            top_idx = np.argsort(-tsims)[: min(80, tsims.shape[0])]
        id_to_sim = {int(store.text_evidence_ids[i]): float(tsims[i]) for i in top_idx}

        conn = store.connect_ro()
        try:
            t_id_low = str(getattr(text_encoder, "model_id", "") or "").lower()
            is_multilingual_sem = any(m in t_id_low for m in ("bge", "e5", "multilingual", "xlm"))
            ev_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(evidence)")}
            lang_col_sql = ", lang" if "lang" in ev_cols else ", '' AS lang"
            placeholders = ",".join("?" for _ in id_to_sim)
            rows = conn.execute(
                f"SELECT id, vid, kind, start_ms, end_ms, raw_text, window_coverage{lang_col_sql} FROM evidence WHERE id IN ({placeholders})",
                list(id_to_sim.keys()),
            ).fetchall()
            sem_win_best: dict[int, tuple[float, float, float, Any, bool, bool]] = {}
            cap_sem_win_best: dict[int, tuple[float, float, float, Any, bool]] = {}
            for row in rows:
                vid = row["vid"]
                if restrict_vids and vid not in restrict_vids:
                    continue
                row_kind = str(row["kind"] or "ASR")
                if row_kind == "CAPTION" and not enable_caption_channel:
                    continue
                sim_val = id_to_sim[int(row["id"])]
                if sim_val <= 0.05:
                    continue
                if row_kind != "CAPTION" and is_multilingual_sem and _is_noisy_asr_for_sem(str(row["raw_text"])):
                    continue
                ev_s, ev_e = int(row["start_ms"]), int(row["end_ms"])
                cov_norm = max(1, int(row["window_coverage"]))
                rel_sim = sim_val
                ch_med, ch_span = (cap_med, cap_span) if row_kind == "CAPTION" else (sem_med, sem_span)
                if cfg.adaptive_query_weights and ch_span > 1e-5:
                    rel_sim = max(0.0, (sim_val - ch_med) / ch_span)
                    if rel_sim <= 0:
                        continue
                row_lang = str(row["lang"] or "").lower()[:2]
                is_cross_lingual = (
                    row_kind != "CAPTION"
                    and is_multilingual_sem
                    and query_lang in ("vi", "en")
                    and row_lang in ("vi", "en")
                    and row_lang != query_lang
                )
                adj_sim = rel_sim if (is_cross_lingual or row_kind == "CAPTION") else (rel_sim / (1.0 + 0.15 * (cov_norm - 1)))
                for w in store.windows_by_vid.get(vid, []):
                    core_overlap = min(w.end_ms, ev_e) > max(w.start_ms, ev_s)
                    halo_overlap = (
                        cfg.halo_ms > 0
                        and not core_overlap
                        and min(w.end_ms + cfg.halo_ms, ev_e) > max(w.start_ms - cfg.halo_ms, ev_s)
                    )
                    if not core_overlap and not halo_overlap:
                        continue
                    eff = adj_sim * (1.0 if core_overlap else cfg.halo_weight)
                    if row_kind == "CAPTION":
                        if not core_overlap:
                            continue
                        prev_c = cap_sem_win_best.get(w.win_id)
                        if prev_c is None or eff > prev_c[0]:
                            cap_sem_win_best[w.win_id] = (eff, rel_sim, sim_val, row, False)
                    else:
                        prev = sem_win_best.get(w.win_id)
                        if prev is None or eff > prev[0]:
                            sem_win_best[w.win_id] = (eff, rel_sim, sim_val, row, not core_overlap, is_cross_lingual)

            ranked_sem = sorted(sem_win_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
            for rank_idx, (win_id, (eff, rel_sim, raw_cos, row, in_halo, is_cross_lingual)) in enumerate(
                ranked_sem[: cfg.top_windows_per_channel], start=1
            ):
                w = win_lookup[win_id]
                strong_xling = (
                    is_cross_lingual
                    and cfg.adaptive_query_weights
                    and not in_halo
                    and rel_sim >= 0.75
                    and sem_span >= 0.035
                )
                if strong_xling:
                    # Bù nhánh từ vựng FTS5 không thể khớp bề mặt khi truy vấn và lời thoại khác ngôn ngữ
                    weight = max(cfg.alpha_asr_sem, alpha_asr * 2.5) * (rel_sim * rel_sim)
                else:
                    weight = cfg.alpha_asr_sem * (eff if cfg.adaptive_query_weights else 1.0)
                contrib = weight / (cfg.rrf_k + rank_idx)
                cand = _ensure_cand(w)
                cand.rrf_score += contrib
                cand.raw_salience = max(cand.raw_salience, float(min(1.0, max(0.0, rel_sim))))
                if not in_halo:
                    cand.semantic_salience = max(cand.semantic_salience, rel_sim if is_cross_lingual else eff)
                ev_s, ev_e = int(row["start_ms"]), int(row["end_ms"])
                if not in_halo and cand.best_image_cos < 0:
                    cand.anchor_ms = max(w.start_ms, min(w.end_ms - 1, (ev_s + ev_e) // 2))
                sem_ev = EvidenceItem(
                    kind="ASR_SEM",
                    at_ms=ev_s,
                    end_ms=ev_e,
                    raw_score=round(eff, 4),
                    snippet=str(row["raw_text"]),
                    in_halo=in_halo,
                )
                if (
                    is_cross_lingual
                    and not in_halo
                    and rank_idx <= 4
                    and rel_sim >= 0.70
                    and cand.text_anchor is None
                    and w.start_ms <= (ev_s + ev_e) // 2 < w.end_ms
                ):
                    cand.text_anchor = sem_ev
                    cand.anchor_strength = max(cand.anchor_strength, weight)
                cand.votes.append(
                    ChannelVote(
                        channel="ASR_SEM",
                        rank=rank_idx,
                        raw_score=round(eff, 4),
                        alpha=round(weight, 3),
                        rrf_score=round(contrib, 5),
                        in_halo=in_halo,
                    )
                )
                cand.evidences.append(sem_ev)

            if cap_sem_win_best and cap_span >= 0.03:
                ranked_cap = sorted(cap_sem_win_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
                for rank_idx, (win_id, (eff, rel_sim, raw_cos, row, in_halo)) in enumerate(
                    ranked_cap[: cfg.top_windows_per_channel], start=1
                ):
                    if rel_sim < 0.65:
                        continue
                    w = win_lookup[win_id]
                    cap_w = (
                        min(0.35, alpha_img * 0.18)
                        * caption_ctx_scale
                        * (rel_sim * rel_sim if cfg.adaptive_query_weights else 1.0)
                    )
                    contrib = cap_w / (cfg.rrf_k + rank_idx)
                    cand = _ensure_cand(w)
                    cand.rrf_score += contrib
                    ev_s, ev_e = int(row["start_ms"]), int(row["end_ms"])
                    cand.votes.append(
                        ChannelVote(
                            channel="CAPTION_SEM",
                            rank=rank_idx,
                            raw_score=round(eff, 4),
                            alpha=round(cap_w, 3),
                            rrf_score=round(contrib, 5),
                            in_halo=in_halo,
                        )
                    )
                    cand.evidences.append(
                        EvidenceItem(
                            kind="CAPTION",
                            at_ms=ev_s,
                            end_ms=ev_e,
                            raw_score=round(eff, 4),
                            snippet=str(row["raw_text"]),
                            in_halo=in_halo,
                        )
                    )
        finally:
            conn.close()
    if timings_acc is not None:
        timings_acc[2] += (time.perf_counter() - t_sem0) * 1000.0

    # Một câu thoại nằm trong nhiều cửa sổ vẫn chỉ có một mốc thời gian thực.
    # Khi cả từ vựng ASR và ngữ nghĩa ASR_SEM cùng xác nhận một mốc lời nói mạnh, cộng phiếu đồng thuận đa nhánh.
    for cand in candidates.values():
        anchor = cand.text_anchor
        if anchor is not None and anchor.end_ms is not None:
            cand.anchor_ms = (anchor.at_ms + anchor.end_ms) // 2
            cand.anchor_frame_id = None  # _build_filmstrip sẽ lấy khung gần mốc chữ/lời
            cand.evidences.remove(anchor)
            cand.evidences.insert(0, anchor)
            if (
                cfg.adaptive_query_weights
                and anchor.kind == "ASR"
                and cand.semantic_salience >= 0.35
                and cand.best_lexical_cov >= 0.50
            ):
                corrob = (0.45 * cand.best_lexical_cov) / (cfg.rrf_k + 1)
                cand.speech_corrob = corrob
                cand.rrf_score += corrob
            elif (
                cfg.adaptive_query_weights
                and anchor.kind in ("ASR", "ASR_SEM")
                and cand.semantic_salience >= 0.55
                and any(v.channel == "ASR" and not v.in_halo and v.rank <= 5 for v in cand.votes)
                and any(v.channel == "ASR_SEM" and not v.in_halo and v.rank <= 5 for v in cand.votes)
            ):
                corrob = (0.45 * max(cand.best_lexical_cov, 0.55)) / (cfg.rrf_k + 1)
                cand.speech_corrob = corrob
                cand.rrf_score += corrob

    # Thưởng lân cận ±1 bước cửa sổ trong cùng video (ưu tiên vùng điểm ổn định hơn đỉnh đơn lẻ)
    if cfg.plateau_neighbor_boost > 0 and candidates:
        by_vid_step: dict[tuple[str, int], float] = {
            (c.win.vid, c.win.step_index): c.rrf_score for c in candidates.values()
        }
        boosts: dict[int, float] = {}
        for win_id, c in candidates.items():
            left = by_vid_step.get((c.win.vid, c.win.step_index - 1), 0.0)
            right = by_vid_step.get((c.win.vid, c.win.step_index + 1), 0.0)
            neighbor_avg = 0.5 * (left + right)
            if neighbor_avg > 0:
                boosts[win_id] = cfg.plateau_neighbor_boost * neighbor_avg
        for win_id, b_val in boosts.items():
            candidates[win_id].rrf_score += b_val
            candidates[win_id].votes.append(
                ChannelVote(
                    channel="PLATEAU",
                    rank=1,
                    raw_score=round(b_val, 5),
                    alpha=round(cfg.plateau_neighbor_boost, 2),
                    rrf_score=round(b_val, 5),
                )
            )

    return candidates, frame_cos_map, eff_weights


def _join_visual_shots(
    store: IndexStore, candidates: dict[int, WindowCandidate], frame_scores: dict[int, float],
    captions: dict[str, CaptionSpans], cfg: ExperimentConfig,
) -> None:
    """Mở rộng đoạn do hình ảnh quyết định, giữ nguyên các mốc ghim bằng lời hoặc chữ."""
    if not candidates or not frame_scores:
        return

    def image_led(c: WindowCandidate) -> bool:
        prim_votes = [v for v in c.votes if v.channel not in ("CAPTION", "CAPTION_SEM")]
        return (
            c.anchor_frame_id is not None and c.text_anchor is None
            and c.best_image_cos >= cfg.min_image_cosine
            and bool(prim_votes)
            and max(prim_votes, key=lambda v: v.rrf_score).channel == "image"
        )

    if not image_led(max(candidates.values(), key=lambda c: c.rrf_score)):
        return
    floor = max(cfg.min_image_cosine, statistics.median(frame_scores.values()))
    peak = max(frame_scores.values())
    if peak <= floor:
        return
    by_video: dict[str, list[WindowCandidate]] = {}
    for cand in candidates.values():
        if image_led(cand):
            by_video.setdefault(cand.win.vid, []).append(cand)

    # Chỉ thêm một phiếu cho phần thời gian được cả ảnh và chữ xác nhận
    # ngoài cửa sổ gốc. Hai cửa sổ cùng một chuỗi không cộng điểm cho nhau.
    supported: dict[tuple[str, VisualScene], list[WindowCandidate]] = {}
    for vid, items in by_video.items():
        scenes = visual_scenes(
            store.shots_by_vid.get(vid, []), store.frames_by_vid.get(vid, []),
            frame_scores, captions.get(vid, {}), floor=floor,
            strong=max(floor, cfg.boundary_cosine_ratio * peak), window_ms=cfg.window_ms,
        )
        for cand in items:
            scene = next((s for s in scenes if s.start_ms <= cand.anchor_ms < s.end_ms), None)
            if scene is None:
                continue
            cand.scene = scene
            if scene.phrases:
                supported.setdefault((vid, scene), []).append(cand)

    ranked = sorted(supported.items(), key=lambda item: -max(c.best_image_cos for c in item[1]))
    for rank, ((_, scene), items) in enumerate(ranked, start=1):
        for cand in items:
            w = cand.win
            shared = min(scene.end_ms, w.end_ms) - max(scene.start_ms, w.start_ms)
            extra_ms = scene.end_ms - scene.start_ms - max(0, shared)
            weight = min(cfg.alpha_image, cfg.alpha_ocr) * min(1.0, extra_ms / cfg.window_ms)
            contribution = weight / (cfg.rrf_k + rank)
            cand.rrf_score += contribution
            cand.votes.append(ChannelVote(
                channel="SCENE_OCR", rank=rank, raw_score=extra_ms / 1000,
                alpha=round(weight, 3), rrf_score=round(contribution, 5),
            ))


def _refine_boundaries_c2(
    store: IndexStore,
    vid: str,
    start_ms: int,
    end_ms: int,
    anchors_ms: list[int],
    evidences: list[EvidenceItem],
    frame_cos_map: dict[int, float],
    cfg: ExperimentConfig,
    *,
    span_multi_card_ocr: bool = False,
) -> tuple[int, int]:
    """Bước C2: Quét khung 1 giây co/giãn biên sát ngưỡng cosine cục bộ & biên OCR/ASR,
    kèm kẹp cảnh `PySceneDetect` nhận biết phương thức (không cắt cụt câu thoại ASR vắt qua cảnh B-roll).
    """
    dur = store.videos[vid].duration_ms
    shots = store.shots_by_vid.get(vid, [(0, dur)])

    core_speech_evs = [
        ev
        for ev in evidences
        if ev.kind in ("ASR", "ASR_SEM", "ASR+SEM") and not ev.in_halo and ev.end_ms
    ]
    core_ocr_evs = [ev for ev in evidences if ev.kind == "OCR" and not ev.in_halo and ev.end_ms]
    core_text_evs = core_speech_evs + core_ocr_evs

    shot_low = 0
    shot_high = dur
    min_single_span_ms = (
        4800 if (len(anchors_ms) == 1 and core_ocr_evs and not span_multi_card_ocr) else 5500
    )
    if cfg.clamp_shot_boundaries and shots and anchors_ms:
        first_a, last_a = min(anchors_ms), max(anchors_ms)
        # Mở rộng phạm vi kẹp shot khi câu thoại hoặc chuỗi phụ đề nhiều thẻ vắt qua các cảnh B-roll
        if len(anchors_ms) == 1 and core_speech_evs and not core_ocr_evs:
            first_a = min(first_a, min(ev.at_ms for ev in core_speech_evs))
            last_a = max(last_a, max((ev.end_ms or ev.at_ms) - 1 for ev in core_speech_evs))
        elif len(anchors_ms) == 1 and span_multi_card_ocr and core_ocr_evs:
            first_a = min(first_a, min(ev.at_ms for ev in core_ocr_evs))
            last_a = max(last_a, max((ev.end_ms or ev.at_ms) - 1 for ev in core_ocr_evs))
        idx_low = 0
        idx_high = len(shots) - 1
        for idx, (s_ms, e_ms) in enumerate(shots):
            if s_ms <= first_a < e_ms:
                shot_low = s_ms
                idx_low = idx
            if s_ms <= last_a < e_ms:
                shot_high = e_ms
                idx_high = idx
        # Chống băm nhỏ micro-shot (< 5.5s) trên video bản tin B-roll chuyển cảnh nhanh:
        # chỉ gộp thêm shot kề nhau nếu shot đó nằm chồng lấn trong cửa sổ truy hồi gốc [start_ms, end_ms)
        if len(anchors_ms) == 1:
            while (shot_high - shot_low) < min_single_span_ms:
                left_ov = 0
                if idx_low > 0:
                    ls, le = shots[idx_low - 1]
                    left_ov = max(0, min(end_ms, le) - max(start_ms, ls))
                right_ov = 0
                if idx_high + 1 < len(shots):
                    rs, re_ms = shots[idx_high + 1]
                    right_ov = max(0, min(end_ms, re_ms) - max(start_ms, rs))
                if left_ov <= 0 and right_ov <= 0:
                    break
                if right_ov >= left_ov:
                    idx_high += 1
                    shot_high = shots[idx_high][1]
                else:
                    idx_low -= 1
                    shot_low = shots[idx_low][0]

    if len(anchors_ms) == 1 and not core_text_evs and (shot_high - shot_low) > cfg.window_ms:
        min_single_span_ms = cfg.window_ms

    # Nếu ảnh chi phối và cảnh ngắn vừa một cửa sổ, giữ cả cảnh dù lưới 4 giây cắt ngang.
    if (
        len(anchors_ms) == 1 and not core_text_evs and cfg.clamp_shot_boundaries
        and min_single_span_ms <= shot_high - shot_low <= cfg.window_ms
    ):
        start_ms, end_ms = shot_low, shot_high
        min_single_span_ms = shot_high - shot_low

    new_s = max(shot_low, start_ms)
    new_e = min(shot_high, end_ms)

    def _ev_lo(ev: EvidenceItem) -> int:
        return max(0, ev.at_ms - 350) if ev.kind in ("ASR", "ASR_SEM", "ASR+SEM") else ev.at_ms

    def _ev_hi(ev: EvidenceItem) -> int:
        base_hi = ev.end_ms or (ev.at_ms + 1000)
        return min(dur, base_hi + 450) if ev.kind in ("ASR", "ASR_SEM", "ASR+SEM") else base_hi

    if core_text_evs and len(anchors_ms) == 1:
        ev_min = min(_ev_lo(ev) for ev in core_text_evs)
        ev_max = max(_ev_hi(ev) for ev in core_text_evs)
        new_s = max(shot_low, min(new_s, ev_min))
        new_e = min(shot_high, max(new_e, ev_max))

    v_frames = store.frames_by_vid.get(vid, [])
    if v_frames and frame_cos_map and anchors_ms:
        in_frames = [
            (fid, pts, frame_cos_map.get(fid, -1.0))
            for (fid, pts, _) in v_frames
            if new_s <= pts < new_e
        ]
        if in_frames:
            peak_cos = max(c for _, _, c in in_frames)
            if peak_cos > 0:
                thresh = cfg.boundary_cosine_ratio * peak_cos
                active_pts = [pts for _, pts, c in in_frames if c >= thresh]
                if active_pts:
                    min_req = min(anchors_ms)
                    max_req = max(anchors_ms) + 1000
                    cand_s = min(min(active_pts), min_req)
                    cand_e = max(max(active_pts) + 1000, max_req)
                    if core_text_evs:
                        cand_s = min(cand_s, min(_ev_lo(ev) for ev in core_text_evs))
                        cand_e = max(cand_e, max(_ev_hi(ev) for ev in core_text_evs))
                    new_s = max(shot_low, cand_s)
                    new_e = min(shot_high, max(new_s + 1000, cand_e))

    # Đệm đối xứng tối thiểu cho truy vấn 1 sự kiện để đỉnh cosine 1 khung (1s) không làm co rúm tIoU
    if len(anchors_ms) == 1 and (new_e - new_s) < min_single_span_ms:
        bound_low = max(0, shot_low)
        bound_high = min(dur, shot_high) if shot_high > shot_low else dur
        target_len = min(min_single_span_ms, bound_high - bound_low)
        if target_len > (new_e - new_s):
            center = (new_s + new_e) // 2
            pad_s = center - target_len // 2
            pad_e = pad_s + target_len
            if pad_s < bound_low:
                pad_s = bound_low
                pad_e = min(bound_high, pad_s + target_len)
            if pad_e > bound_high:
                pad_e = bound_high
                pad_s = max(bound_low, pad_e - target_len)
            new_s = min(new_s, pad_s)
            new_e = max(new_e, pad_e)

    if anchors_ms:
        new_s = max(0, min(new_s, min(anchors_ms)))
        new_e = min(dur, max(new_e, max(anchors_ms) + 500))
    if new_e <= new_s:
        new_e = min(dur, new_s + 1000)
    return new_s, new_e


def _solve_dante_dp_multi_event(
    store: IndexStore,
    clause_candidates: list[dict[int, WindowCandidate]],
    clause_frame_maps: list[dict[int, float]],
    cfg: ExperimentConfig,
    clause_req_nums: list[set[str]] | None = None,
) -> tuple[list[_RawHitCandidate], bool]:
    """Quy hoạch động tuyến tính DANTE `O(k·T)` tổng quát cho chuỗi `k >= 2` sự kiện có thứ tự."""
    num_clauses = len(clause_candidates)
    max_scores = [
        max((c.rrf_score for c in cmap.values()), default=0.0) for cmap in clause_candidates
    ]
    max_saliences = [
        max((c.raw_salience for c in cmap.values()), default=0.0) for cmap in clause_candidates
    ]
    if any(ms <= 0.0 for ms in max_scores) or any(sl <= 0.0 for sl in max_saliences):
        return [], False

    per_vid_clauses: dict[str, list[list[WindowCandidate]]] = {}
    for vid in store.videos:
        per_vid_clauses[vid] = [[] for _ in range(num_clauses)]
    for j, cmap in enumerate(clause_candidates):
        sal_floor = 0.55 * max_saliences[j]
        has_text_anchor = any(c.text_anchor is not None for c in cmap.values())
        req_nums_j = clause_req_nums[j] if clause_req_nums and j < len(clause_req_nums) else set()
        for cand in cmap.values():
            # Khi đã định vị được cụm chữ/lời, không thay bằng một đỉnh ảnh ngẫu nhiên
            # chỉ để thoả điều kiện thứ tự của chuỗi; nhưng vẫn giữ các lần xuất hiện khác
            # của mã/số bắt buộc đã được xác thực trực tiếp trong OCR/ASR.
            if has_text_anchor:
                has_verified_num = bool(
                    req_nums_j
                    and cand.best_lexical_cov >= cfg.min_lexical_coverage
                    and any(
                        not ev.in_halo
                        and ev.kind in ("ASR", "OCR", "ASR_SEM", "ASR+SEM")
                        and req_nums_j.issubset(extract_number_or_code_tokens(ev.snippet))
                        for ev in cand.evidences
                    )
                )
                salient = cand.text_anchor is not None or has_verified_num
            else:
                salient = cand.raw_salience >= sal_floor
            if salient and (
                not cfg.enable_rejection or _cand_passes_channel_floor(cand, cfg)
            ):
                per_vid_clauses[cand.win.vid][j].append(cand)

    merged_frame_cos: dict[int, float] = {}
    for fmap in clause_frame_maps:
        for fid, val in fmap.items():
            merged_frame_cos[fid] = max(merged_frame_cos.get(fid, -1.0), val)

    results: list[_RawHitCandidate] = []
    any_excluded_by_ordering = False
    lam_per_ms = cfg.gap_penalty_lambda / 1000.0

    for vid, v_lists in per_vid_clauses.items():
        if any(len(lst) == 0 for lst in v_lists):
            continue

        for lst in v_lists:
            lst.sort(key=lambda c: (c.anchor_ms, c.win.start_ms))

        dp_scores: list[list[float]] = [
            [-1e18] * len(v_lists[j]) for j in range(num_clauses)
        ]
        backptr: list[list[int]] = [[-1] * len(v_lists[j]) for j in range(num_clauses)]

        for idx0, c0 in enumerate(v_lists[0]):
            dp_scores[0][idx0] = c0.rrf_score / max_scores[0]

        possible_all_stages = True
        for j in range(1, num_clauses):
            prev_list = v_lists[j - 1]
            curr_list = v_lists[j]
            dq: deque[int] = deque()
            u_ptr = 0
            found_any = False

            for idx_curr, c_curr in enumerate(curr_list):
                t_curr = c_curr.anchor_ms
                while u_ptr < len(prev_list) and prev_list[u_ptr].anchor_ms < t_curr:
                    if dp_scores[j - 1][u_ptr] > -1e17:
                        g_u = dp_scores[j - 1][u_ptr] + lam_per_ms * prev_list[u_ptr].anchor_ms
                        while dq:
                            last_u = dq[-1]
                            g_last = (
                                dp_scores[j - 1][last_u] + lam_per_ms * prev_list[last_u].anchor_ms
                            )
                            if g_last <= g_u:
                                dq.pop()
                            else:
                                break
                        dq.append(u_ptr)
                    u_ptr += 1

                while dq and (t_curr - prev_list[dq[0]].anchor_ms) > cfg.max_event_gap_ms:
                    dq.popleft()

                if dq:
                    best_u = dq[0]
                    g_best = dp_scores[j - 1][best_u] + lam_per_ms * prev_list[best_u].anchor_ms
                    norm_s = c_curr.rrf_score / max_scores[j]
                    dp_scores[j][idx_curr] = norm_s - lam_per_ms * t_curr + g_best
                    backptr[j][idx_curr] = best_u
                    found_any = True

            if not found_any:
                possible_all_stages = False
                break

        if not possible_all_stages:
            any_excluded_by_ordering = True
            continue

        last_stage = num_clauses - 1
        for end_idx, chain_score in enumerate(dp_scores[last_stage]):
            if chain_score <= -1e17:
                continue
            chain_cands: list[WindowCandidate] = []
            cur_idx = end_idx
            for j in range(last_stage, -1, -1):
                chain_cands.append(v_lists[j][cur_idx])
                cur_idx = backptr[j][cur_idx]
            chain_cands.reverse()

            anchors = [c.anchor_ms for c in chain_cands]
            hull_start = min(min(c.win.start_ms for c in chain_cands), anchors[0])
            hull_end = min(
                store.videos[vid].duration_ms,
                max(max(c.win.end_ms for c in chain_cands), anchors[-1] + 500),
            )

            combined_evs: list[EvidenceItem] = []
            combined_votes: list[ChannelVote] = []
            for step_idx, c in enumerate(chain_cands, start=1):
                for ev in _compact_display_evidences(c.evidences, max_items=2):
                    combined_evs.append(
                        EvidenceItem(
                            kind=ev.kind,
                            at_ms=ev.at_ms,
                            end_ms=ev.end_ms,
                            raw_score=ev.raw_score,
                            snippet=f"[Vế {step_idx}] {ev.snippet}",
                            bbox=ev.bbox,
                            in_halo=ev.in_halo,
                        )
                    )
                for vt in c.votes:
                    combined_votes.append(
                        ChannelVote(
                            channel=f"E{step_idx}:{vt.channel}",
                            rank=vt.rank,
                            raw_score=vt.raw_score,
                            alpha=vt.alpha,
                            rrf_score=vt.rrf_score,
                            in_halo=vt.in_halo,
                        )
                    )

            if cfg.enable_boundary_refine:
                hull_start, hull_end = _refine_boundaries_c2(
                    store,
                    vid,
                    hull_start,
                    hull_end,
                    anchors,
                    combined_evs,
                    merged_frame_cos,
                    cfg,
                )
                first, last = chain_cands[0].text_anchor, chain_cands[-1].text_anchor
                if first and first.kind in ("ASR", "ASR_SEM"):
                    hull_start = first.at_ms
                if last and last.kind in ("ASR", "ASR_SEM") and last.end_ms is not None:
                    hull_end = min(store.videos[vid].duration_ms, last.end_ms)
                elif last and last.kind == "OCR" and last.end_ms is not None:
                    hull_end = min(hull_end, min(store.videos[vid].duration_ms, max(last.end_ms, anchors[-1] + 1000)))

            raw_rrf_sum = sum(c.rrf_score for c in chain_cands) / num_clauses
            scaled_score = raw_rrf_sum * (chain_score / num_clauses)
            results.append(
                _RawHitCandidate(
                    vid=vid,
                    start_ms=hull_start,
                    end_ms=hull_end,
                    score=scaled_score,
                    anchors_ms=anchors,
                    anchor_frame_id=chain_cands[0].anchor_frame_id,
                    best_image_cos=min(c.best_image_cos for c in chain_cands),
                    best_lexical_cov=min(c.best_lexical_cov for c in chain_cands),
                    passes_channel_floor=all(
                        _cand_passes_channel_floor(
                            c,
                            cfg,
                            min_image_cosine=(
                                max(0.085, cfg.min_image_cosine - 0.025) if store.dim >= 1024 else cfg.min_image_cosine
                            ),
                        )
                        for c in chain_cands
                    ),
                    evidences=combined_evs,
                    votes=combined_votes,
                )
            )

    return results, any_excluded_by_ordering


def _deduplicate_hits(
    raw_hits: list[_RawHitCandidate], tiou_threshold: float, *, merge_shared_frame: bool = False,
) -> list[_RawHitCandidate]:
    """Giữ đoạn mạnh nhất khi trùng khung neo ảnh hoặc vượt ngưỡng tIoU trong cùng video."""
    ordered = sorted(raw_hits, key=lambda h: (-h.score, h.vid, h.start_ms, h.end_ms))
    kept: list[_RawHitCandidate] = []
    for cand in ordered:
        duplicate = any(
            k.vid == cand.vid
            and (
                (merge_shared_frame and k.anchor_frame_id is not None and k.anchor_frame_id == cand.anchor_frame_id)
                or compute_tiou(k.start_ms, k.end_ms, cand.start_ms, cand.end_ms) > tiou_threshold
            )
            for k in kept
        )
        if not duplicate:
            kept.append(cand)
    return kept


def search_index(
    store: IndexStore,
    query: str,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol | None = None,
    text_encoder: TextSemanticEncoderProtocol | None = None,
    k: int = 5,
    override_qvec: np.ndarray | None = None,
    restrict_vids: set[str] | None = None,
    adjust_vector: Callable[[np.ndarray], np.ndarray] | None = None,
    candidate_features: list[np.ndarray] | None = None,
) -> SearchResponse:
    """Chạy tìm kiếm đa phương thức trên chỉ mục `store` kèm thời gian từng bước và điểm từng kênh."""
    t0 = time.perf_counter()

    t_parse0 = time.perf_counter()
    query_lang = detect_query_language(query)
    clauses = parse_ordered_clauses(query) if cfg.enable_temporal_dp else [query.strip()]
    is_multi_event = len(clauses) >= 2 and cfg.enable_temporal_dp
    parse_ms = (time.perf_counter() - t_parse0) * 1000.0

    # Tách thứ tự theo câu gốc trước khi dự đoán dấu (ví dụ "roi" có thể thành "rơi").
    # Với câu tiếng Anh thuần, bỏ qua Claví; với câu pha Việt–Anh, chỉ thêm dấu phần tiếng Việt.
    t_restore = time.perf_counter()
    semantic_clauses, status = clauses, "disabled"
    if cfg.restore_diacritics:
        if query_lang == "en":
            status = "skipped"
        else:
            device = getattr(image_encoder, "device", None) or getattr(text_encoder, "device", None)
            kinds = tuple(k for k, enabled in (("ASR", cfg.enable_asr), ("OCR", cfg.enable_ocr)) if enabled)
            semantic_clauses, status = restore_clauses(
                clauses, device, store=store, kinds=kinds, restrict_vids=restrict_vids,
            )
    diacritics_ms = (time.perf_counter() - t_restore) * 1000.0
    query_info = dict(
        clauses=clauses,
        restored_clauses=semantic_clauses if status == "restored" else [],
        diacritics_status=status,
        query_language=query_lang,
    )

    clause_maps: list[dict[int, WindowCandidate]] = []
    frame_maps: list[dict[int, float]] = []
    acc_ch = [0.0, 0.0, 0.0]  # [image_ms, fts5_ms, hybrid_ms]
    eff_weights: dict[str, float] = {}
    group_shots = (
        cfg.group_visual_shots and cfg.enable_image and cfg.enable_boundary_refine
        and cfg.clamp_shot_boundaries and not is_multi_event and not extract_number_or_code_tokens(query)
    )
    captions: dict[str, CaptionSpans] = {}

    t_id_low = str(getattr(text_encoder, "model_id", "") or "").lower()
    is_multilingual_text = any(m in t_id_low for m in ("bge", "e5", "multilingual", "xlm"))
    has_english_videos = any(
        vid.upper().startswith("EN") or vrec.source_group.upper().startswith("SG_EN")
        for vid, vrec in store.videos.items()
    )

    for cl, semantic_cl in zip(clauses, semantic_clauses, strict=True):
        # Trên kho đơn ngữ Việt, dùng cầu tiếng Việt thay cho câu tiếng Anh ở nhánh FTS5.
        # Trên kho song ngữ có video tiếng Anh, giữ nguyên từ khóa tiếng Anh để khớp trực tiếp ASR/OCR tiếng Anh.
        fts_clause = cl
        fts_clause_alt: str | None = None
        enc_clause = semantic_query_text(semantic_cl) if cfg.adaptive_query_weights else semantic_cl
        txt_enc_clause = enc_clause
        if query_lang in ("en", "mixed"):
            if query_lang == "en" and has_english_videos:
                fts_clause = expand_english_fts_variants(cl)
            vi_bridge = translate_en_to_vi_offline(cl)
            if vi_bridge:
                if query_lang == "en":
                    codes = " ".join(extract_number_or_code_tokens(cl))
                    bridge_q = f"{vi_bridge} {codes}".strip()
                    if has_english_videos:
                        fts_clause_alt = bridge_q
                    else:
                        fts_clause = bridge_q
                    if not is_multilingual_text:
                        txt_enc_clause = vi_bridge
                else:
                    fts_clause = f"{cl} {vi_bridge}"
        if query_lang in ("vi", "mixed") and has_english_videos and fts_clause_alt is None:
            en_bridge = translate_vi_to_en_offline(semantic_cl)
            if en_bridge:
                codes = " ".join(extract_number_or_code_tokens(cl))
                fts_clause_alt = f"{en_bridge} {codes}".strip()
        # Với truy vấn chuỗi đa mệnh đề (k >= 2), tắt vùng đệm halo ±4s để bằng chứng ở vế sau
        # không rò ngược sang cửa sổ của vế trước và phá vỡ thứ tự thời gian.
        clause_cfg = cfg.model_copy(update={"halo_ms": 0}) if (is_multi_event and cfg.enable_rejection) else cfg
        cmap, fmap, w_used = _score_clause_windows(
            store,
            fts_clause,
            clause_cfg,
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            override_qvec=override_qvec if len(clauses) == 1 else None,
            restrict_vids=restrict_vids,
            timings_acc=acc_ch,
            encoder_clause=enc_clause,
            text_encoder_clause=txt_enc_clause,
            fts_clause_alt=fts_clause_alt,
            query_lang=query_lang,
            adjust_vector=adjust_vector if len(clauses) == 1 else None,
            caption_spans=captions if group_shots else None,
        )
        clause_maps.append(cmap)
        frame_maps.append(fmap)
        if not eff_weights:
            eff_weights = w_used

    t_dp0 = time.perf_counter()
    if group_shots:
        _join_visual_shots(store, clause_maps[0], frame_maps[0], captions, cfg)
    vid_best_pre_gate: dict[str, float] = {}
    for cmap in clause_maps:
        for cand in cmap.values():
            vid_best_pre_gate[cand.win.vid] = max(
                vid_best_pre_gate.get(cand.win.vid, 0.0), cand.rrf_score
            )
    pre_gate_top_videos = [
        v for v, _ in sorted(vid_best_pre_gate.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]

    # Mã số phải có mặt trong cùng bằng chứng của đúng vế. Kiểm tra trước DP và
    # gỡ trùng, nếu không một cửa sổ sai mã có thể loại mất cửa sổ đúng mã.
    clause_req_nums = [set(extract_number_or_code_tokens(cl)) for cl in clauses]
    missing_number = False
    if cfg.enable_rejection and cfg.require_number_match and (cfg.enable_ocr or cfg.enable_asr):
        for required, cmap in zip(clause_req_nums, clause_maps):
            if not required or not cmap:
                continue
            for win_id, cand in list(cmap.items()):
                # Chỉ chấp nhận số/mã xuất hiện trực tiếp trong ASR/OCR thực, loại trừ CAPTION/image để chống ảo giác VLM
                if not any(
                    not ev.in_halo and ev.kind in ("ASR", "OCR", "ASR_SEM", "ASR+SEM")
                    and required.issubset(extract_number_or_code_tokens(ev.snippet))
                    for ev in cand.evidences
                ):
                    del cmap[win_id]
            missing_number |= not cmap

    excluded_by_ordering = False
    if is_multi_event:
        raw_hits, excluded_by_ordering = _solve_dante_dp_multi_event(
            store, clause_maps, frame_maps, cfg, clause_req_nums=clause_req_nums
        )
    else:
        raw_hits = []
        cmap0 = clause_maps[0]
        fmap0 = frame_maps[0]
        img_med0 = float(statistics.median(fmap0.values())) if fmap0 else 0.0
        reranker = get_cached_reranker(cfg.reranker_path) if cfg.use_learned_reranker else None
        for cand in cmap0.values():
            s_ms, e_ms = cand.win.start_ms, cand.win.end_ms
            cand_score = cand.rrf_score
            severed_channels: set[str] = set()
            if cand.scene is not None:
                s_ms, e_ms = cand.scene.start_ms, cand.scene.end_ms
            elif cfg.enable_boundary_refine:
                anchor = cand.text_anchor
                boundary_evidence = [ev for ev in cand.evidences if ev.kind != "CAPTION"]
                if anchor:
                    boundary_evidence = [anchor]
                elif cfg.adaptive_query_weights and cand.anchor_frame_id is not None:
                    # Không để vài từ trùng tình cờ kéo dài đoạn qua vết cắt cảnh.
                    image_vote = sum(v.rrf_score for v in cand.votes if v.channel == "image")
                    prim_rrf = sum(v.rrf_score for v in cand.votes if v.channel not in ("CAPTION", "CAPTION_SEM"))
                    if image_vote > prim_rrf / 2:
                        boundary_evidence = []
                if anchor and anchor.end_ms is not None and (
                    anchor.kind == "ASR" or (anchor.kind == "OCR" and cand.multi_card_ocr)
                ):
                    if anchor.kind == "ASR":
                        dur_v = store.videos[cand.win.vid].duration_ms
                        s_ms = max(0, anchor.at_ms - 300)
                        e_ms = min(dur_v, anchor.end_ms + 350)
                    else:
                        s_ms, e_ms = anchor.at_ms, anchor.end_ms
                s_ms, e_ms = _refine_boundaries_c2(
                    store,
                    cand.win.vid,
                    s_ms,
                    e_ms,
                    [cand.anchor_ms],
                    boundary_evidence,
                    fmap0,
                    cfg,
                    span_multi_card_ocr=cand.multi_card_ocr,
                )
                # Nếu kẹp biên cảnh cắt rời đoạn khỏi bằng chứng lời/chữ gốc, hạ phiếu core đó về mức vùng đệm
                if cfg.adaptive_query_weights and cfg.clamp_shot_boundaries:
                    for vt in cand.votes:
                        if vt.in_halo or vt.channel not in ("ASR", "OCR", "ASR_SEM"):
                            continue
                        still_overlaps = any(
                            ev.kind == vt.channel
                            and not ev.in_halo
                            and ev.end_ms is not None
                            and min(e_ms, ev.end_ms) > max(s_ms, ev.at_ms)
                            for ev in cand.evidences
                        )
                        if not still_overlaps:
                            cand_score -= vt.rrf_score * (1.0 - cfg.halo_weight)
                            severed_channels.add(vt.channel)

            v_by_ch = {"image": 0.0, "ASR": 0.0, "OCR": 0.0, "ASR_SEM": 0.0, "PLATEAU": 0.0, "SCENE_OCR": 0.0}
            v_caption = 0.0
            core_active: set[str] = set()
            for vt in cand.votes:
                val = vt.rrf_score
                if vt.channel in severed_channels and not vt.in_halo:
                    val *= cfg.halo_weight
                elif not vt.in_halo and vt.channel in ("image", "ASR", "OCR", "ASR_SEM"):
                    core_active.add(vt.channel)
                if vt.channel in v_by_ch:
                    v_by_ch[vt.channel] += val
                elif vt.channel in ("CAPTION", "CAPTION_SEM"):
                    v_caption += val
            feat_vec = build_candidate_feature_vector(
                vote_image=v_by_ch["image"],
                vote_asr=v_by_ch["ASR"],
                vote_ocr=v_by_ch["OCR"],
                vote_asr_sem=v_by_ch["ASR_SEM"],
                vote_plateau=v_by_ch["PLATEAU"],
                vote_scene_ocr=v_by_ch["SCENE_OCR"],
                speech_corrob=cand.speech_corrob,
                best_lexical_cov=cand.best_lexical_cov,
                visual_margin=max(0.0, cand.best_image_cos - img_med0) if cand.best_image_cos > 0 else 0.0,
                active_core_channels=len(core_active),
            )
            if reranker is not None:
                cand_score = reranker.score(feat_vec) + 0.55 * v_caption

            raw_hits.append(
                _RawHitCandidate(
                    vid=cand.win.vid,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    score=cand_score,
                    anchors_ms=[cand.anchor_ms],
                    anchor_frame_id=cand.anchor_frame_id,
                    best_image_cos=cand.best_image_cos,
                    best_lexical_cov=cand.best_lexical_cov,
                    passes_channel_floor=_cand_passes_channel_floor(
                        cand,
                        cfg,
                        min_image_cosine=(
                            max(0.085, cfg.min_image_cosine - 0.025) if store.dim >= 1024 else cfg.min_image_cosine
                        ),
                    ),
                    evidences=cand.evidences,
                    votes=cand.votes,
                    features=feat_vec,
                )
            )
    fusion_dp_ms = (time.perf_counter() - t_dp0) * 1000.0

    t_post0 = time.perf_counter()
    total_corpus_windows = max(1, len(store.windows))
    all_window_scores = [h.score for h in raw_hits]
    if len(all_window_scores) < total_corpus_windows:
        all_window_scores.extend([0.0] * (total_corpus_windows - len(all_window_scores)))
    corpus_median_score = float(statistics.median(all_window_scores))

    deduped = _deduplicate_hits(raw_hits, cfg.dedup_tiou_threshold, merge_shared_frame=group_shots)

    def _make_timings() -> tuple[float, StageTimings]:
        post_ms = (time.perf_counter() - t_post0) * 1000.0
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return round(tot_ms, 3), StageTimings(
            parse_ms=round(parse_ms, 3),
            diacritics_ms=round(diacritics_ms, 3),
            image_ms=round(acc_ch[0], 3),
            fts5_ms=round(acc_ch[1], 3),
            hybrid_asr_ms=round(acc_ch[2], 3),
            fusion_dp_ms=round(fusion_dp_ms, 3),
            post_gate_ms=round(post_ms, 3),
            total_ms=round(tot_ms, 3),
        )

    diag: DiagnosticReason = "ok"
    if not deduped:
        diag = "excluded_by_ordering" if excluded_by_ordering else "no_candidates"
        if missing_number:
            diag = "missing_number_token"
        el_ms, st_timings = _make_timings()
        return SearchResponse(
            status="no_match",
            index=store.version,
            config_id=cfg.config_id,
            elapsed_ms=el_ms,
            timings=st_timings,
            effective_weights=eff_weights,
            **query_info,
            pre_gate_top_videos=pre_gate_top_videos,
            diagnostic_reason=diag,
            hits=[],
        )

    if cfg.enable_rejection:
        top_hit = deduped[0]
        if not top_hit.passes_channel_floor or top_hit.score < cfg.min_rrf_score:
            el_ms, st_timings = _make_timings()
            return SearchResponse(
                status="no_match",
                index=store.version,
                config_id=cfg.config_id,
                elapsed_ms=el_ms,
                timings=st_timings,
                effective_weights=eff_weights,
                **query_info,
                pre_gate_top_videos=pre_gate_top_videos,
                diagnostic_reason="low_primary_score",
                hits=[],
            )

        if top_hit.best_lexical_cov < 0.95 and total_corpus_windows >= 4:
            if (top_hit.score - corpus_median_score) < cfg.min_peak_to_median_margin:
                el_ms, st_timings = _make_timings()
                return SearchResponse(
                    status="no_match",
                    index=store.version,
                    config_id=cfg.config_id,
                    elapsed_ms=el_ms,
                    timings=st_timings,
                    effective_weights=eff_weights,
                    **query_info,
                    pre_gate_top_videos=pre_gate_top_videos,
                    diagnostic_reason="low_confidence_margin",
                    hits=[],
                )

    final_hits: list[SearchHit] = []
    for rank_i, h in enumerate(deduped[:k], start=1):
        # Training needs the exact features used for scoring, before display truncation.
        if candidate_features is not None and h.features is not None:
            candidate_features.append(h.features)
        primary_anchor = h.anchors_ms[0] if h.anchors_ms else (h.start_ms + h.end_ms) // 2
        thumb_url, resolved_fid, strip = _build_filmstrip(
            store, h.vid, primary_anchor, halo_ms=cfg.halo_ms
        )
        final_hits.append(
            SearchHit(
                vid=h.vid,
                start_ms=h.start_ms,
                end_ms=h.end_ms,
                rank=rank_i,
                score=round(h.score, 6),
                anchors_ms=h.anchors_ms,
                anchor_frame_id=h.anchor_frame_id if h.anchor_frame_id is not None else resolved_fid,
                thumb=thumb_url,
                evidence=_compact_display_evidences(h.evidences, max_items=6),
                channel_votes=h.votes,
                filmstrip=strip,
            )
        )

    el_ms, st_timings = _make_timings()
    return SearchResponse(
        status="ok",
        index=store.version,
        config_id=cfg.config_id,
        elapsed_ms=el_ms,
        timings=st_timings,
        effective_weights=eff_weights,
        **query_info,
        pre_gate_top_videos=pre_gate_top_videos,
        diagnostic_reason="ok",
        hits=final_hits,
    )


def compare_configs_ab(
    store: IndexStore,
    req: ABCompareRequest,
    left_cfg: ExperimentConfig,
    right_cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol | None = None,
    text_encoder: TextSemanticEncoderProtocol | None = None,
) -> ABCompareResponse:
    """Chạy đối chứng song song 2 cấu hình thí nghiệm (ví dụ `A1` vs `D1`) và tóm tắt sự khác biệt."""
    eff_right = apply_sandbox_overrides(right_cfg, req.right_overrides)
    left_resp = search_index(
        store, req.query, left_cfg, image_encoder=image_encoder, text_encoder=text_encoder, k=req.k
    )
    right_resp = search_index(
        store, req.query, eff_right, image_encoder=image_encoder, text_encoder=text_encoder, k=req.k
    )

    diffs: list[str] = []
    if left_resp.status != right_resp.status:
        diffs.append(
            f"Trạng thái phản hồi đổi từ '{left_resp.status}' ({left_resp.diagnostic_reason}) "
            f"sang '{right_resp.status}' ({right_resp.diagnostic_reason})."
        )
    if left_resp.hits and right_resp.hits:
        l1, r1 = left_resp.hits[0], right_resp.hits[0]
        if l1.vid != r1.vid:
            diffs.append(
                f"Đổi video Hạng #1: {left_cfg.config_id} chọn {l1.vid} [{l1.start_ms}..{l1.end_ms} ms), "
                f"trong khi {eff_right.config_id} đưa {r1.vid} [{r1.start_ms}..{r1.end_ms} ms) lên đầu."
            )
        else:
            ov = compute_tiou(l1.start_ms, l1.end_ms, r1.start_ms, r1.end_ms)
            diffs.append(
                f"Cùng chọn {r1.vid} ở Hạng #1; độ trùng biên thời gian tIoU giữa hai cấu hình = {ov:.3f} "
                f"([{l1.start_ms}..{l1.end_ms}) vs [{r1.start_ms}..{r1.end_ms}))."
            )
    diffs.append(
        f"Độ trễ: {left_cfg.config_id} = {left_resp.elapsed_ms:.2f} ms vs "
        f"{eff_right.config_id} = {right_resp.elapsed_ms:.2f} ms."
    )
    return ABCompareResponse(query=req.query, left=left_resp, right=right_resp, diff_summary=diffs)


def search_similar_frames(
    store: IndexStore, frame_id: int, k: int = 8, exclude_same_window_ms: int = 2000
) -> list[SimilarFrameHit]:
    """Tìm khung hình tương tự (`Query-by-Frame`) trực tiếp trên ma trận `mmap`."""
    if frame_id not in store.frame_lookup:
        raise KeyError(f"Không tồn tại frame_id={frame_id}")
    src_vid, src_pts, _ = store.frame_lookup[frame_id]
    qvec = np.asarray(store.vectors[frame_id], dtype=np.float32)
    sims = np.asarray(store.vectors @ qvec, dtype=np.float32)
    order = np.argsort(-sims)

    out: list[SimilarFrameHit] = []
    for idx in order:
        fid = int(idx)
        vid, pts, thumb_rel = store.frame_lookup[fid]
        if vid == src_vid and abs(pts - src_pts) <= exclude_same_window_ms:
            continue
        out.append(
            SimilarFrameHit(
                frame_id=fid,
                vid=vid,
                pts_ms=pts,
                cosine=round(float(sims[fid]), 4),
                thumb=f"/thumb/{store.version}/{thumb_rel.lstrip('/')}",
            )
        )
        if len(out) >= k:
            break
    return out


def refine_session_search(
    store: IndexStore,
    req: RefineRequest,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol,
    text_encoder: TextSemanticEncoderProtocol | None = None,
    alpha: float = 1.0,
    beta: float = 0.65,
    gamma: float = 0.40,
) -> SearchResponse:
    """Tinh chỉnh truy vấn nhiều lượt kèm phản hồi liên quan Rocchio (`POST /api/refine`)."""
    merged_query = (
        f"{req.base_query.strip()} {req.followup_query.strip()}".strip()
        if req.followup_query.strip()
        else req.base_query.strip()
    )
    pos_ids = [fid for fid in req.positive_frame_ids if fid in store.frame_lookup]
    neg_ids = [fid for fid in req.negative_frame_ids if fid in store.frame_lookup]

    anchor_img_vec: np.ndarray | None = None
    if req.anchor_image_base64 and req.anchor_image_base64.strip():
        encode_pil = getattr(image_encoder, "encode_pil_images", None)
        if encode_pil is not None:
            pil_img = decode_base64_image(req.anchor_image_base64)
            anchor_img_vec = np.asarray(encode_pil([pil_img])[0], dtype=np.float32)

    def apply_feedback(qvec: np.ndarray) -> np.ndarray:
        if anchor_img_vec is not None:
            w_img = float(req.image_weight)
            base_v = l2_normalize_rows(w_img * anchor_img_vec + (1.0 - w_img) * qvec)
        else:
            base_v = qvec
        rocchio = alpha * base_v
        if pos_ids:
            pos_mean = np.mean(np.asarray(store.vectors[pos_ids], dtype=np.float32), axis=0)
            rocchio = rocchio + beta * l2_normalize_rows(pos_mean)
        if neg_ids:
            neg_mean = np.mean(np.asarray(store.vectors[neg_ids], dtype=np.float32), axis=0)
            rocchio = rocchio - gamma * l2_normalize_rows(neg_mean)
        return l2_normalize_rows(rocchio)

    vids_filter = set(req.restrict_vids) if req.restrict_vids else None
    return search_index(
        store,
        merged_query,
        cfg,
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        k=req.k,
        adjust_vector=apply_feedback if (pos_ids or neg_ids or anchor_img_vec is not None) else None,
        restrict_vids=vids_filter,
    )
