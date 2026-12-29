"""Truy vấn ngược (Pha 1): tìm bằng ảnh ngoài, clip ngắn có thứ tự, ảnh+chữ và giải thích đoạn."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
import json
import random
import re
import time
from typing import Any, Literal

import numpy as np

from sir.contracts import (
    ChannelVote,
    ClipSearchRequest,
    EvidenceItem,
    ExperimentConfig,
    ImageSearchRequest,
    RandomRoundItem,
    RandomRoundsRequest,
    RandomRoundsResponse,
    SceneCaptionRecord,
    SearchHit,
    SearchResponse,
    SegmentExplainRequest,
    SegmentExplanation,
    SimilarFrameHit,
    StageTimings,
)
from sir.encoders import (
    QueryEncoderProtocol,
    TextSemanticEncoderProtocol,
    decode_base64_image,
    l2_normalize_rows,
)
from sir.search import (
    _build_filmstrip,
    _compact_display_evidences,
    _refine_boundaries_c2,
    compute_tiou,
)
from sir.storage import IndexStore, WindowSpec
from sir.vietnamese import (
    build_fts5_or_query,
    extract_content_syllables,
    fold_vietnamese_ascii,
)


_SHOT_VEC_CACHE: dict[tuple[str, int], tuple[list[tuple[str, int, int, list[int]]], np.ndarray]] = {}


def get_shot_vectors(store: IndexStore) -> tuple[list[tuple[str, int, int, list[int]]], np.ndarray]:
    """Tạo và lưu đệm vector đại diện mức cảnh (`PySceneDetect`) để lọc thô cho tìm ảnh và clip."""
    cache_key = (str(store.index_dir), int(store.vectors.shape[0]))
    cached = _SHOT_VEC_CACHE.get(cache_key)
    if cached is not None:
        return cached

    meta: list[tuple[str, int, int, list[int]]] = []
    vecs: list[np.ndarray] = []
    for vid, shots in store.shots_by_vid.items():
        frames = store.frames_by_vid.get(vid, [])
        if not frames:
            continue
        for s_ms, e_ms in shots:
            fids = [fid for (fid, pts, _) in frames if s_ms <= pts < e_ms]
            if not fids:
                # Dự phòng khung gần tâm cảnh nhất nếu shot ngắn hơn bước 1 giây
                mid = (s_ms + e_ms) // 2
                nearest = min(frames, key=lambda f: abs(f[1] - mid))
                fids = [nearest[0]]
            mean_v = np.mean(np.asarray(store.vectors[fids], dtype=np.float32), axis=0)
            meta.append((vid, s_ms, e_ms, fids))
            vecs.append(l2_normalize_rows(mean_v))

    mat = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, store.dim), dtype=np.float32)
    result = (meta, mat)
    if len(_SHOT_VEC_CACHE) > 8:
        _SHOT_VEC_CACHE.clear()
    _SHOT_VEC_CACHE[cache_key] = result
    return result


def _dedup_spans(
    items: list[tuple[str, int, int, float, Any]], tiou_thresh: float = 0.65
) -> list[tuple[str, int, int, float, Any]]:
    ordered = sorted(items, key=lambda x: (-x[3], x[0], x[1]))
    kept: list[tuple[str, int, int, float, Any]] = []
    for cand in ordered:
        vid, s, e = cand[0], cand[1], cand[2]
        if any(
            k[0] == vid and compute_tiou(s, e, k[1], k[2]) >= tiou_thresh
            for k in kept
        ):
            continue
        kept.append(cand)
    return kept


def _fts_window_bonus(
    store: IndexStore,
    text: str,
    *,
    kinds: tuple[str, ...],
    restrict_vids: set[str] | None,
    halo_ms: int,
    halo_weight: float,
) -> tuple[dict[int, tuple[float, list[EvidenceItem]]], float]:
    """Chấm điểm phụ trợ FTS5 (OCR/ASR) cho truy vấn ảnh+chữ hoặc ảnh chứa biển hiệu."""
    t0 = time.perf_counter()
    expr = build_fts5_or_query(text)
    if not expr or not kinds:
        return {}, 0.0
    content_ascii = {fold_vietnamese_ascii(s) for s in extract_content_syllables(text)}
    if not content_ascii:
        return {}, 0.0

    placeholders = ",".join("?" for _ in kinds)
    win_scores: dict[int, tuple[float, list[EvidenceItem]]] = {}
    with closing(store.connect_ro()) as conn:
        rows = conn.execute(
            f"""
            SELECT e.id, e.vid, e.kind, e.start_ms, e.end_ms, e.raw_text, e.tokens_ascii,
                   e.window_coverage, -bm25(evidence_fts) AS bm25_pos
            FROM evidence_fts JOIN evidence e ON e.id = evidence_fts.rowid
            WHERE evidence_fts MATCH ? AND e.kind IN ({placeholders})
            ORDER BY bm25_pos DESC, e.id ASC LIMIT 120
            """,
            (expr, *kinds),
        ).fetchall()

    for r in rows:
        vid = str(r["vid"])
        if restrict_vids and vid not in restrict_vids:
            continue
        toks = set(str(r["tokens_ascii"]).split())
        cov = len(content_ascii & toks) / max(1, len(content_ascii))
        if cov < 0.25:
            continue
        ev_s, ev_e = int(r["start_ms"]), int(r["end_ms"])
        base = max(1e-5, float(r["bm25_pos"])) * cov / max(1, int(r["window_coverage"]))
        for w in store.windows_by_vid.get(vid, []):
            core_ov = min(w.end_ms, ev_e) > max(w.start_ms, ev_s)
            halo_ov = (
                not core_ov
                and halo_ms > 0
                and min(w.end_ms + halo_ms, ev_e) > max(w.start_ms - halo_ms, ev_s)
            )
            if not core_ov and not halo_ov:
                continue
            sc = base * (1.0 if core_ov else halo_weight)
            ev_item = EvidenceItem(
                kind=str(r["kind"]),  # type: ignore[arg-type]
                at_ms=ev_s,
                end_ms=ev_e,
                raw_score=round(sc, 4),
                snippet=str(r["raw_text"]),
                in_halo=not core_ov,
            )
            prev = win_scores.get(w.win_id)
            if prev is None:
                win_scores[w.win_id] = (sc, [ev_item])
            else:
                win_scores[w.win_id] = (max(prev[0], sc), prev[1] + [ev_item])

    return win_scores, (time.perf_counter() - t0) * 1000.0


def search_by_image(
    store: IndexStore,
    req: ImageSearchRequest,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol,
    text_encoder: TextSemanticEncoderProtocol | None = None,
) -> SearchResponse:
    """Tìm đoạn video `[start_ms, end_ms)` từ ảnh tải lên hoặc khung neo, có thể ghép thêm chữ."""
    t0 = time.perf_counter()
    t_img0 = time.perf_counter()

    source_frame_info: tuple[str, int] | None = None
    if req.image_base64 and req.image_base64.strip():
        pil_img = decode_base64_image(req.image_base64)
        encode_pil = getattr(image_encoder, "encode_pil_images", None)
        if encode_pil is None:
            raise RuntimeError("Bộ mã hóa hiện tại không hỗ trợ mã hóa ảnh đầu vào")
        img_vec = np.asarray(encode_pil([pil_img])[0], dtype=np.float32)
    else:
        assert req.frame_id is not None
        if req.frame_id not in store.frame_lookup:
            raise KeyError(f"Không tồn tại frame_id={req.frame_id}")
        src_vid, src_pts, _ = store.frame_lookup[req.frame_id]
        source_frame_info = (src_vid, src_pts)
        img_vec = np.asarray(store.vectors[req.frame_id], dtype=np.float32)

    mod_text = req.text_modifier.strip()
    if mod_text:
        txt_vec = np.asarray(image_encoder.encode_query(mod_text), dtype=np.float32)
        w_img = float(req.image_weight)
        qvec = l2_normalize_rows(w_img * img_vec + (1.0 - w_img) * txt_vec)
    else:
        qvec = l2_normalize_rows(img_vec)

    vids_filter = set(req.restrict_vids) if req.restrict_vids else None
    all_sims = np.asarray(store.vectors @ qvec, dtype=np.float32)

    # Lọc thô theo mức cảnh khi kho lớn (> 50.000 khung hình) để giữ độ trễ thấp
    candidate_fids: set[int] | None = None
    if store.vectors.shape[0] > 50_000:
        shot_meta, shot_mat = get_shot_vectors(store)
        if shot_mat.shape[0] > 0:
            shot_sims = shot_mat @ qvec
            top_shot_idx = np.argsort(-shot_sims)[:60]
            candidate_fids = set()
            for si in top_shot_idx:
                vid_s, _, _, fids_s = shot_meta[int(si)]
                if vids_filter and vid_s not in vids_filter:
                    continue
                candidate_fids.update(fids_s)

    frame_cos_map: dict[int, float] = {}
    win_img_best: dict[int, tuple[float, int, int]] = {}  # win_id -> (best_cos, best_fid, best_pts)
    win_lookup: dict[int, WindowSpec] = {w.win_id: w for w in store.windows}

    for vid, frames in store.frames_by_vid.items():
        if vids_filter and vid not in vids_filter:
            continue
        vid_wins = store.windows_by_vid.get(vid, [])
        if not vid_wins:
            continue
        for fid, pts, _ in frames:
            if candidate_fids is not None and fid not in candidate_fids:
                continue
            if (
                source_frame_info is not None
                and req.exclude_same_window_ms > 0
                and vid == source_frame_info[0]
                and abs(pts - source_frame_info[1]) <= req.exclude_same_window_ms
            ):
                continue
            cos_val = float(all_sims[fid])
            frame_cos_map[fid] = cos_val
            for w in vid_wins:
                if w.start_ms <= pts < w.end_ms:
                    prev = win_img_best.get(w.win_id)
                    if prev is None or cos_val > prev[0]:
                        win_img_best[w.win_id] = (cos_val, fid, pts)

    image_ms = (time.perf_counter() - t_img0) * 1000.0

    # Ghép thêm tín hiệu FTS5 từ chữ OCR trên ảnh hoặc mô tả chữ kèm theo
    fts_ms = 0.0
    text_bonuses: dict[int, tuple[float, list[EvidenceItem]]] = {}
    if req.ocr_text.strip():
        b_ocr, dt_o = _fts_window_bonus(
            store, req.ocr_text.strip(), kinds=("OCR",), restrict_vids=vids_filter,
            halo_ms=cfg.halo_ms, halo_weight=cfg.halo_weight,
        )
        fts_ms += dt_o
        for wid, pair in b_ocr.items():
            text_bonuses[wid] = pair
    if mod_text:
        b_mod, dt_m = _fts_window_bonus(
            store, mod_text, kinds=("ASR", "OCR"), restrict_vids=vids_filter,
            halo_ms=cfg.halo_ms, halo_weight=cfg.halo_weight,
        )
        fts_ms += dt_m
        for wid, (sc, evs) in b_mod.items():
            if wid in text_bonuses:
                text_bonuses[wid] = (text_bonuses[wid][0] + sc, text_bonuses[wid][1] + evs)
            else:
                text_bonuses[wid] = (sc, evs)

    t_fuse0 = time.perf_counter()
    ranked_img = sorted(win_img_best.items(), key=lambda kv: (-kv[1][0], kv[0]))
    ranked_txt = sorted(text_bonuses.items(), key=lambda kv: (-kv[1][0], kv[0]))
    txt_rank = {wid: idx for idx, (wid, _) in enumerate(ranked_txt, start=1)}

    raw_items: list[tuple[str, int, int, float, dict[str, Any]]] = []
    for rank_i, (wid, (cos_v, fid, pts)) in enumerate(ranked_img[: max(40, req.k * 6)], start=1):
        w = win_lookup[wid]
        img_rrf = (2.0 * max(0.0, cos_v)) / (cfg.rrf_k + rank_i)
        votes = [
            ChannelVote(
                channel="IMAGE_QUERY",
                rank=rank_i,
                raw_score=round(cos_v, 4),
                alpha=round(req.image_weight if mod_text else 1.0, 3),
                rrf_score=round(img_rrf, 5),
            )
        ]
        evs = [
            EvidenceItem(
                kind="image",
                at_ms=pts,
                end_ms=min(store.videos[w.vid].duration_ms, pts + 1000),
                raw_score=round(cos_v, 4),
                snippet=mod_text or "Khớp trực quan ảnh đầu vào",
            )
        ]
        score = img_rrf
        if wid in txt_rank:
            tr = txt_rank[wid]
            tsc, tevs = text_bonuses[wid]
            txt_rrf = 1.0 / (cfg.rrf_k + tr)
            score += txt_rrf
            votes.append(
                ChannelVote(
                    channel="TEXT_AUX",
                    rank=tr,
                    raw_score=round(tsc, 4),
                    alpha=1.0,
                    rrf_score=round(txt_rrf, 5),
                )
            )
            evs.extend(tevs[:3])

        s_ms, e_ms = _refine_boundaries_c2(
            store, w.vid, w.start_ms, w.end_ms, [pts], [], frame_cos_map, cfg
        )
        raw_items.append((w.vid, s_ms, e_ms, score, {"anchor": pts, "fid": fid, "votes": votes, "evs": evs}))

    deduped = _dedup_spans(raw_items, tiou_thresh=cfg.dedup_tiou_threshold)
    pre_gate_top = []
    for vid, *_ in deduped:
        if vid not in pre_gate_top:
            pre_gate_top.append(vid)
        if len(pre_gate_top) >= 5:
            break

    hits: list[SearchHit] = []
    for rank_out, (vid, s_ms, e_ms, sc, payload) in enumerate(deduped[: req.k], start=1):
        thumb_url, resolved_fid, strip = _build_filmstrip(store, vid, payload["anchor"], halo_ms=cfg.halo_ms)
        hits.append(
            SearchHit(
                vid=vid,
                start_ms=s_ms,
                end_ms=e_ms,
                rank=rank_out,
                score=round(sc, 6),
                anchors_ms=[payload["anchor"]],
                anchor_frame_id=payload["fid"] if payload["fid"] is not None else resolved_fid,
                thumb=thumb_url,
                evidence=_compact_display_evidences(payload["evs"], max_items=6),
                channel_votes=payload["votes"],
                filmstrip=strip,
            )
        )

    fusion_ms = (time.perf_counter() - t_fuse0) * 1000.0
    tot_ms = (time.perf_counter() - t0) * 1000.0
    mode_tag = "REVERSE_COMPOSED" if mod_text else "REVERSE_IMAGE"
    return SearchResponse(
        status="ok" if hits else "no_match",
        index=store.version,
        config_id=mode_tag,
        elapsed_ms=round(tot_ms, 3),
        timings=StageTimings(
            image_ms=round(image_ms, 3),
            fts5_ms=round(fts_ms, 3),
            fusion_dp_ms=round(fusion_ms, 3),
            total_ms=round(tot_ms, 3),
        ),
        effective_weights={
            "image": round(req.image_weight if mod_text else 1.0, 3),
            "text_modifier": round(1.0 - req.image_weight, 3) if mod_text else 0.0,
        },
        clauses=[mod_text] if mod_text else ["[image]"],
        diacritics_status="skipped",
        pre_gate_top_videos=pre_gate_top,
        diagnostic_reason="ok" if hits else "no_candidates",
        hits=hits,
    )


def _align_sequence_monotone(
    sim_mat: np.ndarray,
    target_pts: list[int],
    query_deltas_ms: list[int],
    *,
    max_step_ms: int = 8000,
    step_penalty: float = 0.025,
) -> list[tuple[float, list[int]]]:
    """Căn chỉnh chuỗi vector clip `Q (m x T)` theo thứ tự thời gian tăng dần trên 1 video.

    Trả về các đoạn khớp tốt nhất `(mean_aligned_score, matched_target_indices)` có chiều dài `m`.
    """
    m, t_len = sim_mat.shape
    if m == 0 or t_len == 0:
        return []
    if m == 1:
        best_j = int(np.argmax(sim_mat[0]))
        return [(float(sim_mat[0, best_j]), [best_j])]

    # Nếu video đích ít khung hơn m, rơi về Chamfer trung bình theo khung gần nhất
    if t_len < m:
        best_js = [int(np.argmax(sim_mat[i])) for i in range(m)]
        score = float(np.mean([sim_mat[i, j] for i, j in enumerate(best_js)]))
        return [(score, best_js)]

    neg_inf = -1e9
    dp = np.full((m, t_len), neg_inf, dtype=np.float64)
    back = np.full((m, t_len), -1, dtype=np.int32)
    dp[0, :] = sim_mat[0, :]

    for i in range(1, m):
        exp_dt = max(500, query_deltas_ms[i - 1])
        for j in range(i, t_len):
            best_val = neg_inf
            best_p = -1
            # Quét lùi các khung p < j trong trần khoảng cách max_step_ms
            for p in range(j - 1, i - 2, -1):
                dt = target_pts[j] - target_pts[p]
                if dt <= 0:
                    continue
                if dt > max_step_ms:
                    break
                pen = step_penalty * abs(dt - exp_dt) / 1000.0
                cand_val = dp[i - 1, p] + float(sim_mat[i, j]) - pen
                if cand_val > best_val:
                    best_val = cand_val
                    best_p = p
            dp[i, j] = best_val
            back[i, j] = best_p

    # Trích tất cả các điểm kết thúc hợp lệ và chọn đỉnh theo từng vùng không chồng lấn
    end_order = np.argsort(-dp[m - 1, :])
    out: list[tuple[float, list[int]]] = []
    used_ranges: list[tuple[int, int]] = []
    for end_j_np in end_order:
        end_j = int(end_j_np)
        total_sc = float(dp[m - 1, end_j])
        if total_sc <= neg_inf / 2:
            break
        path = [0] * m
        cur = end_j
        valid = True
        for i in range(m - 1, -1, -1):
            if cur < 0:
                valid = False
                break
            path[i] = cur
            cur = int(back[i, cur])
        if not valid:
            continue
        p_s, p_e = target_pts[path[0]], target_pts[path[-1]] + 1000
        if any(compute_tiou(p_s, p_e, us, ue) >= 0.55 for us, ue in used_ranges):
            continue
        used_ranges.append((p_s, p_e))
        out.append((total_sc / m, path))
        if len(out) >= 6:
            break
    return out


def search_by_clip(
    store: IndexStore,
    req: ClipSearchRequest,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol | None = None,
) -> SearchResponse:
    """Tìm đoạn tương tự hoặc trùng lặp bằng chuỗi khung hình clip có bảo toàn thứ tự thời gian."""
    t0 = time.perf_counter()
    t_img0 = time.perf_counter()

    source_span: tuple[str, int, int] | None = None
    if req.frames_base64:
        if image_encoder is None or getattr(image_encoder, "encode_pil_images", None) is None:
            raise RuntimeError("Thiếu bộ mã hóa ảnh để xử lý frames_base64")
        pils = [decode_base64_image(b) for b in req.frames_base64]
        q_seq = np.asarray(image_encoder.encode_pil_images(pils), dtype=np.float32)  # type: ignore[attr-defined]
        query_deltas = [1000] * max(0, q_seq.shape[0] - 1)
    else:
        assert req.vid is not None and req.start_ms is not None and req.end_ms is not None
        if req.vid not in store.videos:
            raise KeyError(f"Không tồn tại mã video '{req.vid}'")
        v_frames = store.frames_by_vid.get(req.vid, [])
        sel = [f for f in v_frames if req.start_ms <= f[1] < req.end_ms]
        if not sel and v_frames:
            mid = (req.start_ms + req.end_ms) // 2
            sel = [min(v_frames, key=lambda f: abs(f[1] - mid))]
        # Lấy tối đa 15 khung phân bố đều nếu đoạn dài hơn 15 giây
        if len(sel) > 15:
            idxs = np.linspace(0, len(sel) - 1, 15, dtype=int)
            sel = [sel[int(i)] for i in idxs]
        fids = [f[0] for f in sel]
        q_seq = np.asarray(store.vectors[fids], dtype=np.float32)
        query_deltas = [max(500, sel[i + 1][1] - sel[i][1]) for i in range(len(sel) - 1)]
        source_span = (req.vid, req.start_ms, req.end_ms)

    if q_seq.shape[0] == 0:
        raise ValueError("Clip truy vấn không có khung hình hợp lệ")

    # Tầng thô: lọc video/cảnh ứng viên qua vector trung bình trên shot_vectors
    mean_q = l2_normalize_rows(np.mean(q_seq, axis=0))
    vids_filter = set(req.restrict_vids) if req.restrict_vids else None
    shot_meta, shot_mat = get_shot_vectors(store)
    candidate_vids: set[str] = set()
    if shot_mat.shape[0] > 0:
        shot_sims = shot_mat @ mean_q
        top_n = min(shot_mat.shape[0], 100)
        for si in np.argsort(-shot_sims)[:top_n]:
            vid_s = shot_meta[int(si)][0]
            if not vids_filter or vid_s in vids_filter:
                candidate_vids.add(vid_s)
    else:
        candidate_vids = set(store.videos.keys())
        if vids_filter:
            candidate_vids &= vids_filter

    image_ms = (time.perf_counter() - t_img0) * 1000.0
    t_dp0 = time.perf_counter()

    raw_items: list[tuple[str, int, int, float, dict[str, Any]]] = []
    for vid in sorted(candidate_vids):
        v_frames = store.frames_by_vid.get(vid, [])
        if not v_frames:
            continue
        fids = [f[0] for f in v_frames]
        pts_list = [f[1] for f in v_frames]
        v_mat = np.asarray(store.vectors[fids], dtype=np.float32)
        sim_mat = q_seq @ v_mat.T  # (m, T_vid)
        aligned = _align_sequence_monotone(sim_mat, pts_list, query_deltas)
        dur = store.videos[vid].duration_ms
        for mean_sc, path in aligned:
            s_ms = pts_list[path[0]]
            e_ms = min(dur, max(s_ms + 1000, pts_list[path[-1]] + 1000))
            if (
                req.exclude_self
                and source_span is not None
                and vid == source_span[0]
                and compute_tiou(s_ms, e_ms, source_span[1], source_span[2]) >= 0.45
            ):
                continue
            anchors = [pts_list[j] for j in path]
            mid_j = path[len(path) // 2]
            raw_items.append(
                (
                    vid,
                    s_ms,
                    e_ms,
                    float(mean_sc),
                    {
                        "anchors": anchors,
                        "fid": fids[mid_j],
                        "mid_pts": pts_list[mid_j],
                        "m": q_seq.shape[0],
                    },
                )
            )

    deduped = _dedup_spans(raw_items, tiou_thresh=0.6)
    pre_gate_top: list[str] = []
    for vid, *_ in deduped:
        if vid not in pre_gate_top:
            pre_gate_top.append(vid)
        if len(pre_gate_top) >= 5:
            break

    hits: list[SearchHit] = []
    for rank_i, (vid, s_ms, e_ms, sc, pl) in enumerate(deduped[: req.k], start=1):
        thumb_url, resolved_fid, strip = _build_filmstrip(store, vid, pl["mid_pts"], halo_ms=cfg.halo_ms)
        votes = [
            ChannelVote(
                channel="CLIP_ALIGN",
                rank=rank_i,
                raw_score=round(sc, 4),
                alpha=1.0,
                rrf_score=round(sc, 5),
            )
        ]
        evs = [
            EvidenceItem(
                kind="image",
                at_ms=s_ms,
                end_ms=e_ms,
                raw_score=round(sc, 4),
                snippet=f"Căn chỉnh tuần tự {pl['m']} khung hình clip (cosine TB {sc:.3f})",
            )
        ]
        hits.append(
            SearchHit(
                vid=vid,
                start_ms=s_ms,
                end_ms=e_ms,
                rank=rank_i,
                score=round(sc, 6),
                anchors_ms=pl["anchors"],
                anchor_frame_id=pl["fid"] if pl["fid"] is not None else resolved_fid,
                thumb=thumb_url,
                evidence=evs,
                channel_votes=votes,
                filmstrip=strip,
            )
        )

    dp_ms = (time.perf_counter() - t_dp0) * 1000.0
    tot_ms = (time.perf_counter() - t0) * 1000.0
    return SearchResponse(
        status="ok" if hits else "no_match",
        index=store.version,
        config_id="REVERSE_CLIP",
        elapsed_ms=round(tot_ms, 3),
        timings=StageTimings(
            image_ms=round(image_ms, 3),
            fusion_dp_ms=round(dp_ms, 3),
            total_ms=round(tot_ms, 3),
        ),
        effective_weights={"clip_frames": float(q_seq.shape[0])},
        clauses=[f"[clip:{q_seq.shape[0]}f]"],
        diacritics_status="skipped",
        pre_gate_top_videos=pre_gate_top,
        diagnostic_reason="ok" if hits else "no_candidates",
        hits=hits,
    )


def explain_segment(
    store: IndexStore,
    req: SegmentExplainRequest,
    *,
    cached_captions: list[SceneCaptionRecord] | None = None,
) -> SegmentExplanation:
    """Trả ngược hồ sơ bằng chứng (shots, ASR, OCR, từ khóa, gợi ý truy vấn, cảnh tương tự) cho 1 đoạn."""
    if req.vid not in store.videos:
        raise KeyError(f"Không tồn tại mã video '{req.vid}'")
    dur = store.videos[req.vid].duration_ms
    s_ms = max(0, min(req.start_ms, dur - 1))
    e_ms = max(s_ms + 1, min(req.end_ms, dur))

    shots = [
        {"start_ms": ss, "end_ms": ee}
        for (ss, ee) in store.shots_by_vid.get(req.vid, [])
        if min(e_ms, ee) > max(s_ms, ss)
    ]

    asr_segments: list[dict[str, object]] = []
    ocr_lines: list[dict[str, object]] = []
    db_captions: list[SceneCaptionRecord] = []

    with closing(store.connect_ro()) as conn:
        for r in conn.execute(
            """
            SELECT kind, start_ms, end_ms, raw_text, conf
            FROM evidence
            WHERE vid = ? AND end_ms > ? AND start_ms < ?
            ORDER BY start_ms ASC
            """,
            (req.vid, s_ms, e_ms),
        ):
            item = {
                "start_ms": int(r["start_ms"]),
                "end_ms": int(r["end_ms"]),
                "text": str(r["raw_text"]),
                "conf": round(float(r["conf"]), 3),
            }
            if r["kind"] == "ASR":
                asr_segments.append(item)
            elif r["kind"] == "OCR":
                ocr_lines.append(item)

        has_cap_tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='scene_captions'"
        ).fetchone()
        if has_cap_tbl:
            for r in conn.execute(
                """
                SELECT scene_id, vid, start_ms, end_ms, caption_vi, caption_en, actions_json, entities_json, source
                FROM scene_captions
                WHERE vid = ? AND end_ms > ? AND start_ms < ?
                ORDER BY start_ms ASC
                """,
                (req.vid, s_ms, e_ms),
            ):
                db_captions.append(
                    SceneCaptionRecord(
                        scene_id=int(r["scene_id"]),
                        vid=str(r["vid"]),
                        start_ms=int(r["start_ms"]),
                        end_ms=int(r["end_ms"]),
                        caption_vi=str(r["caption_vi"]),
                        caption_en=str(r["caption_en"]),
                        actions=json.loads(r["actions_json"] or "[]"),
                        entities=json.loads(r["entities_json"] or "[]"),
                        source="vlm" if r["source"] == "vlm" else "extractive",
                    )
                )

    overlapping_caps = db_captions or [
        c for c in (cached_captions or [])
        if c.vid == req.vid and min(e_ms, c.end_ms) > max(s_ms, c.start_ms)
    ]

    # Rút trích từ khóa nổi bật (ưu tiên bigram trước, rồi âm tiết nội dung)
    kw_counts: Counter[str] = Counter()
    all_texts = [str(a["text"]) for a in asr_segments] + [str(o["text"]) for o in ocr_lines]
    for txt in all_texts:
        syls = extract_content_syllables(txt)
        for a, b in zip(syls, syls[1:]):
            kw_counts[f"{a} {b}"] += 2
        for w in syls:
            if len(w) >= 2:
                kw_counts[w] += 1
    keywords = [w for w, _ in kw_counts.most_common(12)]

    # Gợi ý truy vấn ngược trực tiếp từ bằng chứng trong đoạn
    suggested: list[str] = []
    if ocr_lines:
        top_ocr = max(ocr_lines, key=lambda x: len(str(x["text"])))
        suggested.append(f'Màn hình hiện chữ "{str(top_ocr["text"])[:80]}"')
    if asr_segments:
        joined_asr = " ".join(str(a["text"]) for a in asr_segments[:2]).strip()
        if joined_asr:
            suggested.append(joined_asr[:140])
    if len(keywords) >= 3:
        suggested.append(" ".join(keywords[:4]))

    # Tìm cảnh tương tự ngoài đoạn hiện tại từ vector trung bình SigLIP 2 của đoạn
    v_frames = store.frames_by_vid.get(req.vid, [])
    seg_fids = [f[0] for f in v_frames if s_ms <= f[1] < e_ms]
    if not seg_fids and v_frames:
        mid = (s_ms + e_ms) // 2
        seg_fids = [min(v_frames, key=lambda f: abs(f[1] - mid))[0]]

    similar_frames: list[SimilarFrameHit] = []
    if seg_fids:
        seg_vec = l2_normalize_rows(np.mean(np.asarray(store.vectors[seg_fids], dtype=np.float32), axis=0))
        sims = np.asarray(store.vectors @ seg_vec, dtype=np.float32)
        for idx in np.argsort(-sims):
            fid = int(idx)
            f_vid, f_pts, f_thumb = store.frame_lookup[fid]
            if f_vid == req.vid and (s_ms - 2000) <= f_pts <= (e_ms + 2000):
                continue
            if any(h.vid == f_vid and abs(h.pts_ms - f_pts) <= 2500 for h in similar_frames):
                continue
            similar_frames.append(
                SimilarFrameHit(
                    frame_id=fid,
                    vid=f_vid,
                    pts_ms=f_pts,
                    cosine=round(float(sims[fid]), 4),
                    thumb=f"/thumb/{store.version}/{f_thumb.lstrip('/')}",
                )
            )
            if len(similar_frames) >= req.similar_k:
                break

    return SegmentExplanation(
        index=store.version,
        vid=req.vid,
        start_ms=s_ms,
        end_ms=e_ms,
        shots=shots,
        asr_segments=asr_segments,
        ocr_lines=ocr_lines,
        keywords=keywords,
        suggested_queries=suggested,
        similar_frames=similar_frames,
        scene_captions=overlapping_caps,
    )


_SILENT_VIDEO_PROMPTS: dict[str, str] = {
    "EXT16": "Kiến trúc và đường làng An Bằng ở Thừa Thiên Huế",
    "EXT17": "Không gian kiến trúc bên trong Bưu điện Trung tâm Sài Gòn",
    "EXT19": "Dạo quanh mặt tiền Bưu điện Trung tâm Sài Gòn",
    "EXT20": "Không gian buôn bán nhộn nhịp tại Chợ Hội An",
    "EXT21": "Đoàn người mặc áo đỏ quần trắng xoay chiếc kiệu có rèm xanh",
}
_EMBEDDED_DOT_RE = re.compile(r"[A-Za-zÀ-ỹ]\.[A-Za-zÀ-ỹ]")


def _clean_random_candidate_text(raw: str, *, is_ocr: bool) -> str | None:
    txt = " ".join(str(raw).split()).strip()
    words = txt.split()
    if is_ocr:
        if len(txt) < 14 or len(words) < 3:
            return None
        if _EMBEDDED_DOT_RE.search(txt):
            return None
        tiny_noise = sum(1 for w in words if len(w) == 1 and w.lower() not in ("a", "i", "ở", "ý", "ô"))
        if tiny_noise >= 2:
            return None
        if txt == txt.upper() and any(ch.isalpha() for ch in txt):
            txt = txt.capitalize()
        return txt
    if len(txt) < 18 or len(words) < 4:
        return None
    if _EMBEDDED_DOT_RE.search(txt) or txt.count(".") >= 3:
        return None
    return txt


def _infer_video_languages(store: IndexStore) -> dict[str, Literal["vi", "en"]]:
    """Xác định ngôn ngữ chính (`vi` hoặc `en`) của từng video trong chỉ mục."""
    langs: dict[str, Literal["vi", "en"]] = {}
    en_counts: dict[str, int] = {}
    vi_counts: dict[str, int] = {}

    with closing(store.connect_ro()) as conn:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(evidence)")}
        if "lang" in cols:
            for r in conn.execute("SELECT vid, lang, COUNT(*) AS cnt FROM evidence WHERE lang != '' GROUP BY vid, lang"):
                vid = str(r["vid"])
                lg = str(r["lang"]).lower()
                if lg.startswith("en"):
                    en_counts[vid] = en_counts.get(vid, 0) + int(r["cnt"])
                elif lg.startswith("vi"):
                    vi_counts[vid] = vi_counts.get(vid, 0) + int(r["cnt"])

    for vid, vrec in store.videos.items():
        if en_counts.get(vid, 0) > vi_counts.get(vid, 0):
            langs[vid] = "en"
        elif vid.upper().startswith("EN") or vrec.source_group.upper().startswith("SG_EN"):
            langs[vid] = "en"
        else:
            langs[vid] = "vi"
    return langs


def generate_random_rounds(
    store: IndexStore,
    req: RandomRoundsRequest,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol | None = None,
    text_encoder: TextSemanticEncoderProtocol | None = None,
) -> RandomRoundsResponse:
    """Sinh danh sách nhiều lượt video/truy vấn ngẫu nhiên, pha trộn video Việt và Anh không lặp liền nhau."""
    from sir.search import search_index

    rng = random.Random(req.seed) if req.seed is not None else random.SystemRandom()
    vid_langs = _infer_video_languages(store)
    vi_vids = sorted(v for v, lg in vid_langs.items() if lg == "vi")
    en_vids = sorted(v for v, lg in vid_langs.items() if lg == "en")

    if req.language == "vi":
        pool = list(vi_vids)
    elif req.language == "en":
        pool = list(en_vids)
    else:
        pool = list(vi_vids) + list(en_vids)

    if not pool:
        return RandomRoundsResponse(
            index=store.version,
            mode=req.mode,
            language=req.language,
            total_rounds=0,
            available_vi_videos=len(vi_vids),
            available_en_videos=len(en_vids),
            items=[],
        )

    # Xếp lịch ngẫu nhiên nhiều lượt: nếu có cả Việt và Anh ở chế độ 'all', đảm bảo cả hai đều xuất hiện
    chosen_vids: list[str] = []
    if req.language == "all" and vi_vids and en_vids:
        target_en = max(1, min(len(en_vids), round(req.rounds * 0.4)))
        target_vi = max(0, req.rounds - target_en)
        en_bag = list(en_vids)
        vi_bag = list(vi_vids)
        rng.shuffle(en_bag)
        rng.shuffle(vi_bag)
        picks: list[str] = []
        while len(picks) < target_en:
            picks.extend(en_bag)
            rng.shuffle(en_bag)
        picks = picks[:target_en]
        vi_picks: list[str] = []
        while len(vi_picks) < target_vi:
            vi_picks.extend(vi_bag)
            rng.shuffle(vi_bag)
        picks.extend(vi_picks[:target_vi])
        rng.shuffle(picks)
        # Tránh phát cùng một mã video ở hai lượt liền nhau khi có nhiều hơn 1 video khác nhau
        for i in range(1, len(picks)):
            if picks[i] == picks[i - 1]:
                for j in range(i + 1, len(picks)):
                    if picks[j] != picks[i - 1]:
                        picks[i], picks[j] = picks[j], picks[i]
                        break
        chosen_vids = picks[: req.rounds]
    else:
        bag = list(pool)
        rng.shuffle(bag)
        while len(chosen_vids) < req.rounds:
            for v in bag:
                if chosen_vids and chosen_vids[-1] == v and len(bag) > 1:
                    continue
                chosen_vids.append(v)
                if len(chosen_vids) >= req.rounds:
                    break
            rng.shuffle(bag)

    # Nạp bằng chứng ASR/OCR sạch của các video được chọn (ưu tiên câu thoại ASR rõ nghĩa, dự phòng OCR sạch)
    ev_by_vid: dict[str, list[tuple[str, int, int, str]]] = {v: [] for v in set(chosen_vids)}
    with closing(store.connect_ro()) as conn:
        ev_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(evidence)")}
        lang_filter = " AND (lang = '' OR lang IN ('vi', 'en'))" if "lang" in ev_cols else ""
        for vid in ev_by_vid:
            asr_rows = conn.execute(
                f"SELECT kind, start_ms, end_ms, raw_text FROM evidence WHERE vid = ? AND kind = 'ASR'{lang_filter}",
                (vid,),
            ).fetchall()
            clean_asr = []
            for r in asr_rows:
                cleaned = _clean_random_candidate_text(str(r["raw_text"]), is_ocr=False)
                if cleaned:
                    clean_asr.append((str(r["kind"]), int(r["start_ms"]), int(r["end_ms"]), cleaned))
            if clean_asr:
                ev_by_vid[vid] = clean_asr
                continue
            ocr_rows = conn.execute(
                "SELECT kind, start_ms, end_ms, raw_text, conf FROM evidence WHERE vid = ? AND kind = 'OCR' AND conf >= 0.85",
                (vid,),
            ).fetchall()
            for r in ocr_rows:
                cleaned = _clean_random_candidate_text(str(r["raw_text"]), is_ocr=True)
                if cleaned:
                    ev_by_vid[vid].append((str(r["kind"]), int(r["start_ms"]), int(r["end_ms"]), cleaned))

    items: list[RandomRoundItem] = []
    used_spans: set[tuple[str, int]] = set()
    clip_ms = req.clip_duration_s * 1000

    for idx_r, vid in enumerate(chosen_vids, start=1):
        dur = store.videos[vid].duration_ms
        v_lang = vid_langs[vid]
        cands = [e for e in ev_by_vid.get(vid, []) if (vid, e[1] // 4000) not in used_spans]
        if not cands:
            cands = ev_by_vid.get(vid, [])

        if cands:
            _, ev_s, ev_e, raw_txt = rng.choice(cands)
            used_spans.add((vid, ev_s // 4000))
            words = raw_txt.split()
            query_txt = " ".join(words[: min(12, len(words))])
            base_s = max(0, ev_s)
            base_e = min(dur, max(base_s + min(clip_ms, 3000), min(ev_e, base_s + clip_ms)))
            snippet = raw_txt[:140]
        else:
            shots = store.shots_by_vid.get(vid) or [(0, dur)]
            sh_s, sh_e = rng.choice(shots)
            base_s = sh_s
            base_e = min(dur, max(base_s + 3000, min(sh_e, base_s + clip_ms)))
            silent_prompt = _SILENT_VIDEO_PROMPTS.get(vid)
            query_txt = silent_prompt or f"Cảnh ngẫu nhiên {vid} ({base_s // 1000}s)"
            snippet = silent_prompt or f"Cảnh ngẫu nhiên trên {vid}"

        start_ms, end_ms = base_s, base_e
        anchors = [base_s]
        score = 1.0
        final_vid = vid

        if req.mode == "search" and cands and image_encoder is not None:
            resp = search_index(
                store,
                query_txt,
                cfg,
                image_encoder=image_encoder,
                text_encoder=text_encoder,
                k=5,
            )
            if resp.status == "ok" and resp.hits:
                matched_hit = next(
                    (
                        h
                        for h in resp.hits
                        if req.language == "all" or vid_langs.get(h.vid) == req.language
                    ),
                    None,
                )
                if matched_hit is not None:
                    final_vid = matched_hit.vid
                    start_ms = matched_hit.start_ms
                    end_ms = min(
                        store.videos[final_vid].duration_ms,
                        max(start_ms + 3000, min(matched_hit.end_ms, start_ms + clip_ms)),
                    )
                    anchors = matched_hit.anchors_ms or [start_ms]
                    score = float(matched_hit.score)
                    v_lang = vid_langs.get(final_vid, v_lang)

        thumb_url, _, _ = _build_filmstrip(store, final_vid, anchors[0], halo_ms=cfg.halo_ms)
        items.append(
            RandomRoundItem(
                round_index=idx_r,
                vid=final_vid,
                video_lang=v_lang,
                query=query_txt,
                start_ms=start_ms,
                end_ms=max(start_ms + 1000, end_ms),
                anchors_ms=anchors,
                score=round(score, 5),
                snippet=snippet,
                thumb=thumb_url,
            )
        )

    return RandomRoundsResponse(
        index=store.version,
        mode=req.mode,
        language=req.language,
        total_rounds=len(items),
        available_vi_videos=len(vi_vids),
        available_en_videos=len(en_vids),
        items=items,
    )
