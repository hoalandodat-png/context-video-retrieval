"""Sinh mô tả video 2 tầng (Cảnh -> Chương & Tóm tắt), phân tích video tải lên và tìm video từ đoạn mô tả.

Hỗ trợ hai chế độ:
- `extractive`: Tổng hợp trực tiếp từ cảnh `PySceneDetect`, lời thoại `ASR` và chữ `OCR` (0 MB VRAM, < 20 ms).
- `vlm`: Kết nối máy chủ VLM cục bộ (Ollama `/api/chat` hoặc OpenAI-compatible `/v1/chat/completions`,
  ví dụ `Qwen2.5-VL-3B-Instruct` 4-bit GGUF) gửi lưới ảnh đóng dấu mốc thời gian từ `sir.contact_sheet`
  kèm ngữ cảnh ASR/OCR, rồi gom tầng 2 thành các chương `[start_ms, end_ms)`.
- Kết quả được lưu đệm vào SQLite phụ bên ngoài thư mục chỉ mục gốc để không làm thay đổi mã băm chỉ mục.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import closing
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from typing import Any, Literal
import urllib.error
import urllib.request

import numpy as np

from sir.bilingual import translate_en_to_vi_offline, translate_vi_to_en_offline
from sir.contact_sheet import format_mm_ss, render_contact_sheet
from sir.contracts import (
    ClipSearchRequest,
    DescribeUploadRequest,
    DescribeUploadResponse,
    DescribeVideoRequest,
    DescriptionSearchRequest,
    ExperimentConfig,
    SceneCaptionRecord,
    SearchHit,
    SearchResponse,
    UploadedFrameNote,
    VideoChapter,
    VideoDescriptionResponse,
)
from sir.drive_media import get_external_media_cache_dir, resolve_or_fetch_thumb
from sir.encoders import (
    QueryEncoderProtocol,
    TextSemanticEncoderProtocol,
    decode_base64_image,
    l2_normalize_rows,
)
from sir.storage import IndexStore
from sir.vietnamese import extract_content_syllables, extract_number_or_code_tokens, fold_vietnamese_ascii

_LOG = logging.getLogger(__name__)
_CAPITAL_ENTITY_RE = re.compile(
    r"\b(?:[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ][a-zà-ỹđ0-9]+(?:\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ][a-zà-ỹđ0-9]+)+|[A-Z0-9-]{3,})\b"
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


class CaptionCacheStore:
    """Bộ đệm SQLite phụ cho `scene_captions` và `video_descriptions`, giữ nguyên chỉ mục gốc chỉ đọc."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS video_descriptions (
                    vid TEXT NOT NULL,
                    mode_used TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    summary_vi TEXT NOT NULL,
                    summary_en TEXT NOT NULL,
                    chapters_json TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (vid, mode_used)
                );
                CREATE TABLE IF NOT EXISTS scene_captions (
                    vid TEXT NOT NULL,
                    mode_used TEXT NOT NULL,
                    scene_id INTEGER NOT NULL,
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL,
                    caption_vi TEXT NOT NULL,
                    caption_en TEXT NOT NULL,
                    actions_json TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    asr_text TEXT NOT NULL,
                    ocr_text TEXT NOT NULL,
                    thumbs_json TEXT NOT NULL,
                    PRIMARY KEY (vid, mode_used, scene_id)
                );
                """
            )
            conn.commit()

    def load(
        self, vid: str, index_version: str, duration_ms: int, mode_filter: str | None = None
    ) -> VideoDescriptionResponse | None:
        with closing(self._connect()) as conn:
            if mode_filter in ("extractive", "vlm"):
                row = conn.execute(
                    "SELECT * FROM video_descriptions WHERE vid = ? AND mode_used = ?",
                    (vid, mode_filter),
                ).fetchone()
            else:
                # Ưu tiên bản VLM nếu đã sinh sẵn, rồi mới tới extractive
                row = conn.execute(
                    """
                    SELECT * FROM video_descriptions
                    WHERE vid = ?
                    ORDER BY CASE WHEN mode_used = 'vlm' THEN 0 ELSE 1 END, updated_at DESC
                    LIMIT 1
                    """,
                    (vid,),
                ).fetchone()
            if row is None:
                return None
            used_mode = str(row["mode_used"])
            if used_mode == "extractive" and str(row["model_used"]) != "extractive-v2-bilingual":
                return None
            scene_rows = conn.execute(
                """
                SELECT * FROM scene_captions
                WHERE vid = ? AND mode_used = ?
                ORDER BY scene_id ASC
                """,
                (vid, used_mode),
            ).fetchall()

        scenes = [
            SceneCaptionRecord(
                scene_id=int(sr["scene_id"]),
                vid=str(sr["vid"]),
                start_ms=int(sr["start_ms"]),
                end_ms=int(sr["end_ms"]),
                caption_vi=str(sr["caption_vi"]),
                caption_en=str(sr["caption_en"]),
                actions=json.loads(sr["actions_json"] or "[]"),
                entities=json.loads(sr["entities_json"] or "[]"),
                asr_text=str(sr["asr_text"]),
                ocr_text=str(sr["ocr_text"]),
                source="vlm" if used_mode == "vlm" else "extractive",
                keyframe_thumbs=json.loads(sr["thumbs_json"] or "[]"),
            )
            for sr in scene_rows
        ]
        chapters = [VideoChapter.model_validate(c) for c in json.loads(row["chapters_json"] or "[]")]
        return VideoDescriptionResponse(
            index=index_version,
            vid=vid,
            duration_ms=duration_ms,
            mode_used="vlm" if used_mode == "vlm" else "extractive",
            model_used=str(row["model_used"]),
            cached=True,
            summary_vi=str(row["summary_vi"]),
            summary_en=str(row["summary_en"]),
            chapters=chapters,
            scenes=scenes,
            elapsed_ms=0.0,
        )

    def load_scenes(self, vid: str) -> list[SceneCaptionRecord]:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT mode_used FROM video_descriptions
                WHERE vid = ?
                ORDER BY CASE WHEN mode_used = 'vlm' THEN 0 ELSE 1 END, updated_at DESC
                LIMIT 1
                """,
                (vid,),
            ).fetchone()
            if row is None:
                return []
            used_mode = str(row["mode_used"])
            scene_rows = conn.execute(
                "SELECT * FROM scene_captions WHERE vid = ? AND mode_used = ? ORDER BY scene_id ASC",
                (vid, used_mode),
            ).fetchall()
        return [
            SceneCaptionRecord(
                scene_id=int(sr["scene_id"]),
                vid=str(sr["vid"]),
                start_ms=int(sr["start_ms"]),
                end_ms=int(sr["end_ms"]),
                caption_vi=str(sr["caption_vi"]),
                caption_en=str(sr["caption_en"]),
                actions=json.loads(sr["actions_json"] or "[]"),
                entities=json.loads(sr["entities_json"] or "[]"),
                asr_text=str(sr["asr_text"]),
                ocr_text=str(sr["ocr_text"]),
                source="vlm" if used_mode == "vlm" else "extractive",
                keyframe_thumbs=json.loads(sr["thumbs_json"] or "[]"),
            )
            for sr in scene_rows
        ]

    def save(self, desc: VideoDescriptionResponse) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO video_descriptions
                    (vid, mode_used, model_used, summary_vi, summary_en, chapters_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    desc.vid,
                    desc.mode_used,
                    desc.model_used,
                    desc.summary_vi,
                    desc.summary_en,
                    json.dumps([c.model_dump() for c in desc.chapters], ensure_ascii=False),
                    time.time(),
                ),
            )
            conn.execute(
                "DELETE FROM scene_captions WHERE vid = ? AND mode_used = ?",
                (desc.vid, desc.mode_used),
            )
            for sc in desc.scenes:
                conn.execute(
                    """
                    INSERT INTO scene_captions
                        (vid, mode_used, scene_id, start_ms, end_ms, caption_vi, caption_en,
                         actions_json, entities_json, asr_text, ocr_text, thumbs_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        desc.vid,
                        desc.mode_used,
                        sc.scene_id,
                        sc.start_ms,
                        sc.end_ms,
                        sc.caption_vi,
                        sc.caption_en,
                        json.dumps(sc.actions, ensure_ascii=False),
                        json.dumps(sc.entities, ensure_ascii=False),
                        sc.asr_text,
                        sc.ocr_text,
                        json.dumps(sc.keyframe_thumbs, ensure_ascii=False),
                    ),
                )
            conn.commit()


def default_caption_cache_path(index_version: str) -> Path:
    return get_external_media_cache_dir() / "captions" / f"{index_version}.db"


def group_shots_into_scenes(
    store: IndexStore,
    vid: str,
    *,
    merge_cosine_threshold: float = 0.88,
    min_scene_ms: int = 5000,
    max_scene_ms: int = 45000,
    max_scenes: int = 24,
) -> list[tuple[int, int, np.ndarray]]:
    """Gom các cảnh `PySceneDetect` liền nhau có vector `SigLIP 2` gần nhau thành đoạn sự kiện."""
    dur = store.videos[vid].duration_ms
    raw_shots = store.shots_by_vid.get(vid) or [(0, dur)]
    frames = store.frames_by_vid.get(vid, [])

    def _mean_vec(s_ms: int, e_ms: int) -> np.ndarray:
        fids = [fid for (fid, pts, _) in frames if s_ms <= pts < e_ms]
        if not fids and frames:
            mid = (s_ms + e_ms) // 2
            fids = [min(frames, key=lambda f: abs(f[1] - mid))[0]]
        if not fids:
            v = np.zeros(store.dim, dtype=np.float32)
            v[0] = 1.0
            return v
        return l2_normalize_rows(np.mean(np.asarray(store.vectors[fids], dtype=np.float32), axis=0))

    grouped: list[list[Any]] = []
    for s_ms, e_ms in raw_shots:
        vec = _mean_vec(s_ms, e_ms)
        if not grouped:
            grouped.append([s_ms, e_ms, vec])
            continue
        prev_s, prev_e, prev_vec = grouped[-1]
        sim = float(prev_vec @ vec)
        merged_len = e_ms - prev_s
        if merged_len <= max_scene_ms and (sim >= merge_cosine_threshold or (prev_e - prev_s) < min_scene_ms):
            grouped[-1][1] = e_ms
            grouped[-1][2] = _mean_vec(prev_s, e_ms)
        else:
            grouped.append([s_ms, e_ms, vec])

    # Nếu vẫn vượt quá max_scenes, gộp dần các cặp liền kề có cosine cao nhất
    while len(grouped) > max_scenes and len(grouped) >= 2:
        best_i = max(
            range(len(grouped) - 1),
            key=lambda i: float(grouped[i][2] @ grouped[i + 1][2]),
        )
        ns, ne = grouped[best_i][0], grouped[best_i + 1][1]
        grouped[best_i : best_i + 2] = [[ns, ne, _mean_vec(ns, ne)]]

    return [(int(s), int(e), v) for s, e, v in grouped]


def _extract_entities(text: str) -> list[str]:
    seen: list[str] = []
    for m in _CAPITAL_ENTITY_RE.finditer(text):
        ent = m.group(0).strip()
        if len(ent) >= 3 and ent not in seen:
            seen.append(ent)
    for code in extract_number_or_code_tokens(text):
        if code not in seen:
            seen.append(code)
    return seen[:8]


def _extract_actions(asr_text: str, ocr_text: str) -> list[str]:
    parts: list[str] = []
    for src in (asr_text, ocr_text):
        for seg in re.split(r"[.;!?|\n]+", src):
            cleaned = seg.strip()
            if len(cleaned) >= 12 and cleaned not in parts:
                parts.append(cleaned[:95])
    return parts[:4]


def _parse_vlm_json(raw_text: str) -> dict[str, Any]:
    txt = raw_text.strip()
    m_fence = _JSON_FENCE_RE.search(txt)
    if m_fence:
        txt = m_fence.group(1).strip()
    else:
        first_b = txt.find("{")
        last_b = txt.rfind("}")
        if first_b != -1 and last_b > first_b:
            txt = txt[first_b : last_b + 1]
    obj = json.loads(txt)
    if not isinstance(obj, dict):
        raise ValueError("Phản hồi VLM không phải đối tượng JSON")
    return obj


def _call_local_vlm_http(
    endpoint: str,
    model: str,
    prompt: str,
    *,
    image_b64: str | None = None,
    timeout: int = 90,
) -> dict[str, Any]:
    """Gọi máy chủ VLM/LLM cục bộ (hỗ trợ cả Ollama `/api/chat` và OpenAI `/v1/chat/completions`)."""
    ep = endpoint.strip()
    is_openai = "/v1/chat/completions" in ep or "/chat/completions" in ep

    if is_openai:
        content: Any
        if image_b64:
            content = [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]
        else:
            content = prompt
        payload = {
            "model": model,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": content}],
        }
    else:
        msg: dict[str, Any] = {"role": "user", "content": prompt}
        if image_b64:
            msg["images"] = [image_b64]
        payload = {
            "model": model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1},
            "messages": [msg],
        }

    req = urllib.request.Request(
        ep,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    if is_openai:
        raw_content = str(body["choices"][0]["message"]["content"])
    else:
        raw_content = str(body.get("message", {}).get("content") or body.get("response") or "")
    return _parse_vlm_json(raw_content)


def _is_clean_ocr_snippet(text: str) -> bool:
    s = " ".join(text.split()).strip()
    if len(s) < 10:
        return False
    words = [w for w in re.findall(r"[A-Za-zÀ-ỹđĐ0-9]+", s) if len(w) >= 2]
    if len(words) < 2:
        return False
    if sum(1 for ch in s if ch.isalnum()) / max(1, len(s)) < 0.60:
        return False
    # Lọc các cụm phông nền ngắn lặp đi lặp lại (vd "WORLD ECONOMIC FORUM", "ECO", "VORLD")
    low = s.lower()
    if low in {"world economic forum", "economic forum", "world economic", "vietnam post"}:
        return False
    return True


def _is_clean_asr_snippet(text: str) -> bool:
    s = " ".join(text.split()).strip()
    if len(s) < 12:
        return False
    words = [w for w in re.findall(r"[A-Za-zÀ-ỹđĐ]+", s) if len(w) >= 2]
    if len(words) < 3:
        return False
    if s.count(".") >= 4 and len(s) < 90:
        return False
    return True


def _build_extractive_scene(
    scene_id: int,
    vid: str,
    s_ms: int,
    e_ms: int,
    asr_lines: list[str],
    ocr_lines: list[str],
    thumb_urls: list[str],
    *,
    video_lang: str = "vi",
    visual_tag_vi: str = "",
    visual_tag_en: str = "",
) -> SceneCaptionRecord:
    clean_asr = [ln for ln in asr_lines if _is_clean_asr_snippet(ln)]
    asr_joined = " ".join(clean_asr or asr_lines).strip()
    ocr_unique: list[str] = []
    for ln in ocr_lines:
        if ln and _is_clean_ocr_snippet(ln) and ln not in ocr_unique:
            ocr_unique.append(ln)
    ocr_joined = " | ".join(ocr_unique[:4]).strip()
    raw_ocr_fallback = " | ".join(dict.fromkeys(ln for ln in ocr_lines if ln))[:120]

    span_lbl = f"[{format_mm_ss(s_ms)}–{format_mm_ss(e_ms)})"
    parts_vi: list[str] = []
    parts_en: list[str] = []
    if ocr_joined:
        parts_vi.append(f'Trên hình hiển thị: "{ocr_joined[:120]}"')
        parts_en.append(f'On-screen text: "{ocr_joined[:120]}"')
    if asr_joined:
        parts_vi.append(f"Lời thoại: {asr_joined[:180]}")
        parts_en.append(f"Speech transcript ({video_lang}): {asr_joined[:180]}")
    if not parts_vi:
        if visual_tag_vi:
            parts_vi.append(f"Bối cảnh trực quan {span_lbl}: {visual_tag_vi}.")
            parts_en.append(f"Visual scene {span_lbl}: {visual_tag_en}.")
        elif raw_ocr_fallback:
            parts_vi.append(f'Trên hình hiển thị: "{raw_ocr_fallback}"')
            parts_en.append(f'On-screen text: "{raw_ocr_fallback}"')
        else:
            parts_vi.append(f"Cảnh hình ảnh liên tục {span_lbl} không có lời thoại hay chữ nổi bật.")
            parts_en.append(f"Visual segment {span_lbl} without speech or on-screen text.")

    combined_txt = f"{ocr_joined} {asr_joined}".strip()
    return SceneCaptionRecord(
        scene_id=scene_id,
        vid=vid,
        start_ms=s_ms,
        end_ms=e_ms,
        caption_vi=". ".join(parts_vi),
        caption_en=". ".join(parts_en),
        actions=_extract_actions(asr_joined, ocr_joined),
        entities=_extract_entities(combined_txt),
        asr_text=asr_joined,
        ocr_text=ocr_joined or raw_ocr_fallback,
        source="extractive",
        keyframe_thumbs=thumb_urls,
    )


def _segment_chapters(
    scenes: list[SceneCaptionRecord],
    scene_vecs: list[np.ndarray],
    *,
    fallback_tag_vi: str = "",
    fallback_tag_en: str = "",
    min_chapter_ms: int = 20000,
    max_chapter_ms: int = 120000,
    topic_drop_threshold: float = 0.78,
) -> list[VideoChapter]:
    """Tầng 2: Gom chuỗi cảnh thành các chương `[start_ms, end_ms)` theo độ liên tục ngữ nghĩa."""
    if not scenes:
        return []
    groups: list[list[int]] = [[0]]
    for idx in range(1, len(scenes)):
        cur_grp = groups[-1]
        chap_start = scenes[cur_grp[0]].start_ms
        chap_len = scenes[idx].end_ms - chap_start
        sim = float(scene_vecs[idx - 1] @ scene_vecs[idx])
        if (chap_len > max_chapter_ms) or (
            (scenes[cur_grp[-1]].end_ms - chap_start) >= min_chapter_ms and sim < topic_drop_threshold
        ):
            groups.append([idx])
        else:
            cur_grp.append(idx)

    chapters: list[VideoChapter] = []
    for ch_i, idxs in enumerate(groups, start=1):
        sub_scenes = [scenes[i] for i in idxs]
        ch_s = sub_scenes[0].start_ms
        ch_e = sub_scenes[-1].end_ms

        # Chọn tiêu đề sạch từ lời thoại hoặc dòng chữ OCR có nghĩa, bỏ qua các mảnh watermark ngắn
        title_src = ""
        for sc in sub_scenes:
            if sc.ocr_text:
                cand_ocr = next((p.strip() for p in sc.ocr_text.split("|") if _is_clean_ocr_snippet(p)), "")
                if cand_ocr:
                    title_src = cand_ocr[:75]
                    break
        if not title_src:
            for sc in sub_scenes:
                if sc.asr_text and _is_clean_asr_snippet(sc.asr_text):
                    title_src = sc.asr_text[:80].strip()
                    break
        if not title_src:
            title_src = fallback_tag_vi or f"Phần {ch_i}"

        title_en_src = title_src if title_src != fallback_tag_vi else (fallback_tag_en or f"Part {ch_i}")
        title_vi = f"Chương {ch_i}: {title_src}"
        title_en = f"Chapter {ch_i} ({format_mm_ss(ch_s)}–{format_mm_ss(ch_e)}): {title_en_src}"
        sum_vi = " ".join(sc.caption_vi for sc in sub_scenes[:2])[:280]
        sum_en = " ".join(sc.caption_en for sc in sub_scenes[:2])[:280]
        chapters.append(
            VideoChapter(
                chapter_index=ch_i,
                title_vi=title_vi,
                title_en=title_en,
                start_ms=ch_s,
                end_ms=ch_e,
                summary_vi=sum_vi,
                summary_en=sum_en,
                scene_ids=[sc.scene_id for sc in sub_scenes],
            )
        )
    return chapters


def describe_video(
    store: IndexStore,
    vid: str,
    req: DescribeVideoRequest,
    *,
    project_root: Path | None = None,
    data_root: Path | None = None,
    cache_db_path: Path | None = None,
    image_encoder: QueryEncoderProtocol | None = None,
) -> VideoDescriptionResponse:
    """Sinh mô tả 2 tầng (cảnh + chương + tóm tắt toàn video) cho `vid` có lưu đệm SQLite."""
    t0 = time.perf_counter()
    if vid not in store.videos:
        raise KeyError(f"Không tồn tại mã video '{vid}' trong chỉ mục '{store.version}'")
    dur_ms = store.videos[vid].duration_ms

    cache = CaptionCacheStore(cache_db_path or default_caption_cache_path(store.version))
    if not req.force_refresh:
        mode_filter = None if req.mode == "auto" else req.mode
        hit = cache.load(vid, store.version, dur_ms, mode_filter=mode_filter)
        if hit is not None:
            return hit

    endpoint = (req.vlm_endpoint or os.environ.get("SIR_VLM_ENDPOINT", "")).strip()
    model_name = (req.vlm_model or os.environ.get("SIR_VLM_MODEL", "qwen2.5vl:3b")).strip()

    # Nếu chỉ mục đã đánh sẵn mô tả VLM song ngữ (`caption_vi || caption_en` trong bảng `evidence`),
    # dựng trực tiếp phản hồi VLM ngay cả trên máy mới chưa có tệp đệm cục bộ.
    if not req.force_refresh and (req.mode == "auto" or (req.mode == "vlm" and not endpoint)):
        with closing(store.connect_ro()) as conn:
            pre_caps = conn.execute(
                "SELECT start_ms, end_ms, raw_text FROM evidence WHERE vid = ? AND kind = 'CAPTION' ORDER BY start_ms ASC",
                (vid,),
            ).fetchall()
            if pre_caps and any(" || " in str(r["raw_text"]) for r in pre_caps):
                pre_asr = [
                    (int(r["start_ms"]), int(r["end_ms"]), str(r["raw_text"]).strip())
                    for r in conn.execute(
                        "SELECT start_ms, end_ms, raw_text FROM evidence WHERE vid = ? AND kind = 'ASR' ORDER BY start_ms ASC",
                        (vid,),
                    )
                ]
                pre_ocr = [
                    (int(r["start_ms"]), int(r["end_ms"]), str(r["raw_text"]).strip())
                    for r in conn.execute(
                        "SELECT start_ms, end_ms, raw_text FROM evidence WHERE vid = ? AND kind = 'OCR' ORDER BY start_ms ASC",
                        (vid,),
                    )
                ]
                frames_v = store.frames_by_vid.get(vid, [])
                pre_scenes: list[SceneCaptionRecord] = []
                pre_vecs: list[np.ndarray] = []
                for sc_i, cr in enumerate(pre_caps):
                    s_ms, e_ms = int(cr["start_ms"]), int(cr["end_ms"])
                    parts = [p.strip() for p in str(cr["raw_text"]).split(" || ", 1)]
                    c_vi = parts[0]
                    c_en = parts[1] if len(parts) > 1 and parts[1] else parts[0]
                    seg_f = [f for f in frames_v if s_ms <= f[1] < e_ms]
                    if not seg_f and frames_v:
                        mid = (s_ms + e_ms) // 2
                        seg_f = [min(frames_v, key=lambda f: abs(f[1] - mid))]
                    n_pick = min(len(seg_f), 4)
                    picked = (
                        [seg_f[int(i)] for i in np.linspace(0, len(seg_f) - 1, n_pick, dtype=int)]
                        if n_pick > 0
                        else []
                    )
                    fids = [f[0] for f in seg_f] or [f[0] for f in picked]
                    s_vec = (
                        l2_normalize_rows(np.mean(np.asarray(store.vectors[fids], dtype=np.float32), axis=0))
                        if fids
                        else np.zeros(store.dim, dtype=np.float32)
                    )
                    pre_vecs.append(s_vec)
                    s_asr = " ".join(t for (a, b, t) in pre_asr if min(e_ms, b) > max(s_ms, a)).strip()
                    s_ocr = " | ".join(dict.fromkeys(t for (a, b, t) in pre_ocr if min(e_ms, b) > max(s_ms, a))).strip()
                    pre_scenes.append(
                        SceneCaptionRecord(
                            scene_id=sc_i,
                            vid=vid,
                            start_ms=s_ms,
                            end_ms=e_ms,
                            caption_vi=c_vi,
                            caption_en=c_en,
                            actions=_extract_actions(s_asr or c_vi, s_ocr),
                            entities=_extract_entities(f"{s_ocr} {s_asr} {c_vi}"),
                            asr_text=s_asr,
                            ocr_text=s_ocr,
                            source="vlm",
                            keyframe_thumbs=[f"/thumb/{store.version}/{f[2].lstrip('/')}" for f in picked],
                        )
                    )
                pre_chapters = _segment_chapters(pre_scenes, pre_vecs)
                clean_asr = [t for (_, _, t) in pre_asr if _is_clean_asr_snippet(t)]
                clean_ocr: list[str] = []
                for (_, _, t) in pre_ocr:
                    if _is_clean_ocr_snippet(t) and t not in clean_ocr:
                        clean_ocr.append(t)
                key_speech = " ".join(clean_asr[:2])[:180].strip() or (clean_ocr[0][:100].strip() if clean_ocr else "")
                vis_vi = " ".join(sc.caption_vi for sc in pre_scenes[:2])[:260].strip()
                vis_en = " ".join(sc.caption_en for sc in pre_scenes[:2])[:260].strip()
                sum_vi = f"Video {vid} dài {format_mm_ss(dur_ms)}, gồm {len(pre_scenes)} cảnh mô tả bởi Qwen2.5-VL."
                if key_speech:
                    sum_vi += f' Nội dung chính: "{key_speech}".'
                if vis_vi:
                    sum_vi += f" Hình ảnh: {vis_vi}"
                sum_en = f"Video {vid} ({format_mm_ss(dur_ms)}), {len(pre_scenes)} Qwen2.5-VL captioned scenes."
                if key_speech:
                    sum_en += f' Key transcript: "{key_speech}".'
                if vis_en:
                    sum_en += f" Visuals: {vis_en}"
                pre_resp = VideoDescriptionResponse(
                    index=store.version,
                    vid=vid,
                    duration_ms=dur_ms,
                    mode_used="vlm",
                    model_used="Qwen2.5-VL-7B-Instruct-bnb-4bit (pre-indexed)",
                    cached=True,
                    summary_vi=sum_vi,
                    summary_en=sum_en,
                    chapters=pre_chapters,
                    scenes=pre_scenes,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                cache.save(pre_resp)
                return pre_resp

    try_vlm = req.mode == "vlm" or (req.mode == "auto" and bool(endpoint))
    if req.mode == "vlm" and not endpoint:
        endpoint = "http://127.0.0.1:11434/api/chat"

    grouped_scenes = group_shots_into_scenes(store, vid, max_scenes=req.max_scenes)
    frames_v = store.frames_by_vid.get(vid, [])
    concept_mat = _get_concept_matrix(image_encoder) if image_encoder is not None else None

    # Nạp sẵn ASR/OCR và ngôn ngữ lời thoại của video từ SQLite
    asr_rows: list[tuple[int, int, str]] = []
    ocr_rows: list[tuple[int, int, str]] = []
    lang_counts: Counter[str] = Counter()
    with closing(store.connect_ro()) as conn:
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(evidence)")}
        lang_sql = ", lang" if "lang" in cols else ", '' AS lang"
        for r in conn.execute(
            f"SELECT kind, start_ms, end_ms, raw_text{lang_sql} FROM evidence WHERE vid = ? ORDER BY start_ms ASC",
            (vid,),
        ):
            tup = (int(r["start_ms"]), int(r["end_ms"]), str(r["raw_text"]).strip())
            if r["kind"] == "ASR":
                asr_rows.append(tup)
                rl = str(r["lang"] or "").lower()[:2]
                if rl in ("vi", "en"):
                    lang_counts[rl] += 1
            elif r["kind"] == "OCR":
                ocr_rows.append(tup)

    video_lang = lang_counts.most_common(1)[0][0] if lang_counts else ("en" if vid.upper().startswith("EN") else "vi")

    # Nhận diện bối cảnh trực quan toàn video nếu có bộ mã hóa ảnh
    vid_tag_vi = ""
    vid_tag_en = ""
    if concept_mat is not None and grouped_scenes:
        v_mean = l2_normalize_rows(np.mean(np.vstack([g[2] for g in grouped_scenes]), axis=0))
        top_c = int(np.argmax(concept_mat @ v_mean))
        vid_tag_vi, vid_tag_en = _VISUAL_CONCEPTS[top_c][0], _VISUAL_CONCEPTS[top_c][1]

    scenes: list[SceneCaptionRecord] = []
    scene_vecs: list[np.ndarray] = []
    used_vlm = False
    vlm_failed_once = False

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        for idx, (s_ms, e_ms, s_vec) in enumerate(grouped_scenes):
            scene_vecs.append(s_vec)
            seg_frames = [f for f in frames_v if s_ms <= f[1] < e_ms]
            if not seg_frames and frames_v:
                mid = (s_ms + e_ms) // 2
                seg_frames = [min(frames_v, key=lambda f: abs(f[1] - mid))]
            sample_n = min(len(seg_frames), 5)
            sampled = (
                [seg_frames[int(i)] for i in np.linspace(0, len(seg_frames) - 1, sample_n, dtype=int)]
                if sample_n > 0
                else []
            )
            thumb_urls = [f"/thumb/{store.version}/{f[2].lstrip('/')}" for f in sampled]

            seg_asr = [txt for (a_s, a_e, txt) in asr_rows if min(e_ms, a_e) > max(s_ms, a_s)]
            seg_ocr = [txt for (o_s, o_e, txt) in ocr_rows if min(e_ms, o_e) > max(s_ms, o_s)]

            sc_tag_vi, sc_tag_en = vid_tag_vi, vid_tag_en
            if concept_mat is not None:
                c_idx = int(np.argmax(concept_mat @ s_vec))
                sc_tag_vi, sc_tag_en = _VISUAL_CONCEPTS[c_idx][0], _VISUAL_CONCEPTS[c_idx][1]

            ext_scene = _build_extractive_scene(
                idx,
                vid,
                s_ms,
                e_ms,
                seg_asr,
                seg_ocr,
                thumb_urls,
                video_lang=video_lang,
                visual_tag_vi=sc_tag_vi,
                visual_tag_en=sc_tag_en,
            )

            if try_vlm and not vlm_failed_once:
                # Tạo contact sheet từ các khung hình đại diện nếu tìm thấy ảnh trên đĩa/cache
                cs_inputs: list[tuple[Path, int, str]] = []
                for _, f_pts, f_rel in sampled:
                    cands: list[Path] = [store.index_dir / "thumbs" / f_rel]
                    if data_root is not None:
                        cands.append(data_root / "thumbs" / f_rel)
                    resolved = (
                        resolve_or_fetch_thumb(f_rel, project_root=project_root, local_candidates=cands)
                        if project_root is not None
                        else next((p for p in cands if p.is_file()), None)
                    )
                    cs_inputs.append((resolved or cands[0], f_pts, ""))

                img_b64: str | None = None
                if cs_inputs:
                    cs_png = render_contact_sheet(
                        cs_inputs, tmp_dir / f"scene_{idx:03d}.png", tile_width=240, tile_height=135
                    )
                    img_b64 = base64.b64encode(cs_png.read_bytes()).decode("ascii")

                prompt = (
                    f"Mô tả đoạn video {vid} từ {format_mm_ss(s_ms)} đến {format_mm_ss(e_ms)} dựa trên dải ảnh "
                    f"contact sheet và ngữ cảnh sau.\n"
                    f"ASR: {ext_scene.asr_text or '(trống)'}\n"
                    f"OCR: {ext_scene.ocr_text or '(trống)'}\n"
                    'Chỉ trả về JSON hợp lệ với các khóa: "caption_vi", "caption_en", "actions" (list), "entities" (list).'
                )
                try:
                    vlm_out = _call_local_vlm_http(endpoint, model_name, prompt, image_b64=img_b64)
                    scenes.append(
                        SceneCaptionRecord(
                            scene_id=idx,
                            vid=vid,
                            start_ms=s_ms,
                            end_ms=e_ms,
                            caption_vi=str(vlm_out.get("caption_vi") or ext_scene.caption_vi),
                            caption_en=str(vlm_out.get("caption_en") or ext_scene.caption_en),
                            actions=[str(x) for x in (vlm_out.get("actions") or ext_scene.actions)][:6],
                            entities=[str(x) for x in (vlm_out.get("entities") or ext_scene.entities)][:8],
                            asr_text=ext_scene.asr_text,
                            ocr_text=ext_scene.ocr_text,
                            source="vlm",
                            keyframe_thumbs=thumb_urls,
                        )
                    )
                    used_vlm = True
                    continue
                except Exception as exc:
                    if req.mode == "vlm":
                        raise RuntimeError(
                            f"Không kết nối được máy chủ VLM cục bộ tại '{endpoint}' (model={model_name}): {exc}"
                        ) from exc
                    _LOG.warning("VLM cục bộ không sẵn sàng (%s), chuyển về chế độ extractive.", exc)
                    vlm_failed_once = True

            scenes.append(ext_scene)

    chapters = _segment_chapters(
        scenes, scene_vecs, fallback_tag_vi=vid_tag_vi, fallback_tag_en=vid_tag_en
    )

    # Chọn câu thoại/chữ đại diện sạch nhất để đưa vào tóm tắt song ngữ (đảm bảo tìm ngược chính xác cả hai chiều)
    clean_asr_pool = [txt for (_, _, txt) in asr_rows if _is_clean_asr_snippet(txt)]
    clean_ocr_pool: list[str] = []
    for (_, _, txt) in ocr_rows:
        if _is_clean_ocr_snippet(txt) and txt not in clean_ocr_pool:
            clean_ocr_pool.append(txt)
    key_asr = " ".join(clean_asr_pool[:2])[:210].strip()
    key_ocr = clean_ocr_pool[0][:110].strip() if clean_ocr_pool else ""
    key_content = key_asr or key_ocr

    vi_topic_hint = translate_en_to_vi_offline(key_content) if video_lang == "en" and key_content else ""
    en_topic_hint = translate_vi_to_en_offline(key_content) if video_lang == "vi" and key_content else ""

    # Đặt nội dung thoại/OCR đặc trưng lên trước để tìm ngược luôn khớp chính xác video gốc
    vi_bits: list[str] = []
    if key_content:
        vi_bits.append(f'Nội dung chính: "{key_content}".')
    if vi_topic_hint:
        vi_bits.append(f"Chủ đề: {vi_topic_hint}.")
    if vid_tag_vi:
        vi_bits.append(f"Bối cảnh: {vid_tag_vi}.")
    elif not key_content and chapters:
        vi_bits.append(" ".join(ch.title_vi for ch in chapters[:2]))

    en_bits: list[str] = []
    if key_content:
        en_bits.append(f'Key transcript: "{key_content}".')
    if en_topic_hint:
        en_bits.append(f"Key topics: {en_topic_hint}.")
    if vid_tag_en:
        en_bits.append(f"Visual context: {vid_tag_en}.")
    elif not key_content and chapters:
        en_bits.append(" ".join(ch.title_en for ch in chapters[:2]))

    summary_vi = f"Video {vid} dài {format_mm_ss(dur_ms)}, gồm {len(scenes)} đoạn cảnh và {len(chapters)} chương. " + " ".join(vi_bits)
    summary_en = f"Video {vid} ({format_mm_ss(dur_ms)}), {len(scenes)} grouped scenes across {len(chapters)} chapters. " + " ".join(en_bits)
    if used_vlm and endpoint:
        try:
            timeline = "\n".join(
                f"- [{format_mm_ss(sc.start_ms)}-{format_mm_ss(sc.end_ms)}] VI: {sc.caption_vi} | EN: {sc.caption_en}"
                for sc in scenes
            )
            sum_out = _call_local_vlm_http(
                endpoint,
                model_name,
                f"Tóm tắt ngắn gọn video {vid} dựa trên chuỗi mô tả cảnh sau:\n{timeline}\n"
                'Chỉ trả về JSON: {"summary_vi": "...", "summary_en": "..."}.',
                image_b64=None,
            )
            if sum_out.get("summary_vi"):
                summary_vi = str(sum_out["summary_vi"])
            if sum_out.get("summary_en"):
                summary_en = str(sum_out["summary_en"])
        except Exception as exc:
            _LOG.debug("Bỏ qua lượt tóm tắt text-only từ VLM: %s", exc)

    mode_used: Literal["extractive", "vlm"] = "vlm" if used_vlm else "extractive"
    resp = VideoDescriptionResponse(
        index=store.version,
        vid=vid,
        duration_ms=dur_ms,
        mode_used=mode_used,
        model_used=model_name if used_vlm else "extractive-v2-bilingual",
        cached=False,
        summary_vi=summary_vi,
        summary_en=summary_en,
        chapters=chapters,
        scenes=scenes,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
    cache.save(resp)
    return resp


_VISUAL_CONCEPTS: tuple[tuple[str, str, str], ...] = (
    ("phỏng vấn hoặc diễn giả đang phát biểu", "speaker speaking in an interview or talk", "a person speaking in an interview or conference talk"),
    ("hội nghị và sân khấu thuyết trình", "conference stage presentation", "people at an international conference stage presentation"),
    ("quầy giao dịch và thủ tục hành chính", "service counter and paperwork office", "people doing paperwork at a post office service counter"),
    ("hướng dẫn y tế và rửa tay phòng bệnh", "health tutorial and hand washing", "washing hands with soap and water in a sink health guide"),
    ("bản tin truyền hình có phụ đề trên màn hình", "television news broadcast with captions", "television news broadcast with subtitles and on-screen text"),
    ("trường học, lớp học và giáo dục", "school classroom and education", "students teacher in a school classroom education"),
    ("chợ hải sản và quầy hàng ngoài trời", "seafood market stalls and street vendors", "seafood market stalls fish and street vendors in Vietnam"),
    ("đường phố đô thị và giao thông xe cộ", "city street traffic and cars", "cars and motorbikes moving on a city street"),
    ("kiến trúc công trình và tòa nhà di sản", "historic architecture and landmark building", "historic colonial post office architecture and building facade"),
    ("cảnh sát, lực lượng an ninh và cứu hộ", "police, security and emergency response", "police officers security aviation and emergency rescue"),
    ("thuyền, sông nước và vùng ngập lụt", "boat on river and flooded street", "people in orange life jackets riding wooden boat on flooded street"),
    ("lễ hội văn hóa và diễu hành ngoài trời", "cultural festival and outdoor parade", "traditional outdoor festival parade with crowd in red outfits"),
    ("bầu trời, thiên văn và bản đồ khí hậu", "sky, astronomy and weather map", "solar eclipse in the sky or satellite climate weather map"),
    ("tàu biển, cảng và hàng hải", "naval ship, submarine and maritime port", "submarine ship at naval maritime port ceremony"),
    ("bảo tàng, triển lãm và sự kiện cộng đồng", "museum exhibition and community event", "museum gallery exhibition and community fundraising hall"),
    ("cảnh phim điện ảnh và hậu trường quay phim", "cinema film scene and behind-the-scenes", "actors performing in a movie film scene or behind the scenes"),
)

_CONCEPT_VEC_CACHE: dict[str, np.ndarray] = {}
_DESC_BOILERPLATE_RE = re.compile(
    r"(?:Video\s+\w+\s+(?:dài\s+\d+:\d+|(?:\(\d+:\d+\)))[^\n]*?(?:chương|chapters|Qwen[\d.]+-VL(?:\s+captioned\s+scenes)?)\.?|"
    r"Video\s+\w+\s+(?:dài\s+\d+:\d+|(?:\(\d+:\d+\)))[^.:\n]*[.:]?|"
    r"Tệp\s+'[^']+'\s*\([^)]*\)\s*nổi bật với bối cảnh:|"
    r"Uploaded clip\s+'[^']+'\s*\([^)]*\)\s*primarily depicts|"
    r"Ngữ cảnh khớp gần nhất trong kho\s*\([^)]*\):|"
    r"Closest archive context\s*\([^)]*\):|"
    r"Bối cảnh trực quan\s*\[[^\]]+\]:|Visual scene\s*\[[^\]]+\]:|"
    r"Hình ảnh:|Visuals:|Bối cảnh:|Chủ đề:|Nội dung chính:|Visual context:|Key topics:|Key transcript:|"
    r"Trên hình hiển thị:|Lời thoại:|On-screen text:|Speech transcript\s*(?:\([^)]*\))?:|"
    r"Chương\s+\d+\s*:|Chapter\s+\d+\s*(?:\([^)]*\))?:)",
    re.IGNORECASE,
)


def _get_concept_matrix(image_encoder: QueryEncoderProtocol) -> np.ndarray:
    key = str(getattr(image_encoder, "encoder_id", id(image_encoder)))
    cached = _CONCEPT_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    vecs = [l2_normalize_rows(image_encoder.encode_query(prompt)) for (_, _, prompt) in _VISUAL_CONCEPTS]
    mat = np.vstack(vecs).astype(np.float32)
    if len(_CONCEPT_VEC_CACHE) > 4:
        _CONCEPT_VEC_CACHE.clear()
    _CONCEPT_VEC_CACHE[key] = mat
    return mat


def describe_uploaded_clip(
    store: IndexStore,
    req: DescribeUploadRequest,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol | None = None,
) -> DescribeUploadResponse:
    """Phân tích tệp video tải lên (chuỗi khung hình) -> sinh mô tả song ngữ VI/EN và tìm đoạn khớp trong kho."""
    from sir.reverse import search_by_clip

    t0 = time.perf_counter()
    if image_encoder is None or getattr(image_encoder, "encode_pil_images", None) is None:
        raise RuntimeError("Thiếu bộ mã hóa hình ảnh để phân tích video tải lên")

    pils = [decode_base64_image(b) for b in req.frames_base64]
    q_seq = np.asarray(image_encoder.encode_pil_images(pils), dtype=np.float32)  # type: ignore[attr-defined]
    if q_seq.shape[0] == 0:
        raise ValueError("Không trích được khung hình hợp lệ từ video tải lên")

    # Gắn nhãn bối cảnh trực quan bằng SigLIP 2
    concept_mat = _get_concept_matrix(image_encoder)
    mean_q = l2_normalize_rows(np.mean(q_seq, axis=0))
    mean_concept_sims = concept_mat @ mean_q
    top_c_idx = [int(i) for i in np.argsort(-mean_concept_sims)[:3]]
    tags_vi = [_VISUAL_CONCEPTS[i][0] for i in top_c_idx]
    tags_en = [_VISUAL_CONCEPTS[i][1] for i in top_c_idx]

    # Đối chiếu từng khung mẫu với kho và căn chỉnh chuỗi clip
    frame_notes: list[UploadedFrameNote] = []
    n_frames = q_seq.shape[0]
    step_ms = (req.duration_ms // max(1, n_frames)) if req.duration_ms > 0 else 1000
    has_store_vecs = store.vectors.shape[0] > 0

    for idx_f in range(n_frames):
        fv = l2_normalize_rows(q_seq[idx_f])
        f_csims = concept_mat @ fv
        best_c = int(np.argmax(f_csims))
        near_vid = ""
        near_pts = 0
        near_cos = 0.0
        if has_store_vecs:
            s_all = store.vectors @ fv
            best_fid = int(np.argmax(s_all))
            near_cos = float(s_all[best_fid])
            near_vid, near_pts, _ = store.frame_lookup[best_fid]
        frame_notes.append(
            UploadedFrameNote(
                frame_index=idx_f + 1,
                approx_ms=idx_f * step_ms,
                tag_vi=_VISUAL_CONCEPTS[best_c][0],
                tag_en=_VISUAL_CONCEPTS[best_c][1],
                tag_score=round(float(f_csims[best_c]), 4),
                nearest_vid=near_vid,
                nearest_pts_ms=near_pts,
                nearest_cosine=round(near_cos, 4),
            )
        )

    clip_resp = search_by_clip(
        store,
        ClipSearchRequest(frames_base64=req.frames_base64, exclude_self=False, k=req.k),
        cfg,
        image_encoder=image_encoder,
    )
    matching_hits = clip_resp.hits

    # Lấy thêm lời thoại/OCR từ đoạn khớp mạnh trong kho khi độ tương đồng cao
    matched_context_lines: list[str] = []
    keywords: list[str] = []
    if matching_hits and matching_hits[0].score >= 0.72:
        top_hit = matching_hits[0]
        with closing(store.connect_ro()) as conn:
            rows = conn.execute(
                """
                SELECT kind, raw_text FROM evidence
                WHERE vid = ? AND end_ms > ? AND start_ms < ? AND kind IN ('ASR', 'OCR')
                ORDER BY CASE WHEN kind = 'ASR' THEN 0 ELSE 1 END, start_ms ASC
                LIMIT 6
                """,
                (top_hit.vid, top_hit.start_ms, top_hit.end_ms),
            ).fetchall()
            for r in rows:
                ln = " ".join(str(r["raw_text"]).split()).strip()
                if len(ln) >= 8 and ln not in matched_context_lines:
                    matched_context_lines.append(ln)

    kw_counter: Counter[str] = Counter()
    for src in tags_vi + matched_context_lines:
        for tok in extract_content_syllables(src):
            if len(tok) >= 2:
                kw_counter[tok] += 1
    keywords = [w for w, _ in kw_counter.most_common(8)]

    dur_lbl = format_mm_ss(req.duration_ms) if req.duration_ms > 0 else f"{n_frames} khung"
    summary_vi = (
        f"Tệp '{req.filename}' ({dur_lbl}, {n_frames} khung mẫu) nổi bật với bối cảnh: "
        f"{tags_vi[0]}; ngoài ra có nét tương đồng với {tags_vi[1]}."
    )
    summary_en = (
        f"Uploaded clip '{req.filename}' ({dur_lbl}, {n_frames} sampled frames) primarily depicts "
        f"{tags_en[0]}, with secondary visual cues of {tags_en[1]}."
    )
    if matched_context_lines:
        ctx_snip = matched_context_lines[0][:150]
        summary_vi += f' Ngữ cảnh khớp gần nhất trong kho ({matching_hits[0].vid}): "{ctx_snip}".'
        summary_en += f' Closest archive context ({matching_hits[0].vid}): "{ctx_snip}".'

    # Gọi VLM cục bộ nếu được bật
    endpoint = (req.vlm_endpoint or os.environ.get("SIR_VLM_ENDPOINT", "")).strip()
    model_name = (req.vlm_model or os.environ.get("SIR_VLM_MODEL", "qwen2.5vl:3b")).strip()
    try_vlm = req.mode == "vlm" or (req.mode == "auto" and bool(endpoint))
    if req.mode == "vlm" and not endpoint:
        endpoint = "http://127.0.0.1:11434/api/chat"

    used_vlm = False
    if try_vlm:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            cs_inputs: list[tuple[Path, int, str]] = []
            for idx_p, im in enumerate(pils[:6]):
                fp = tmp_dir / f"up_{idx_p:02d}.jpg"
                im.save(fp, format="JPEG", quality=85)
                cs_inputs.append((fp, idx_p * step_ms, ""))
            cs_png = render_contact_sheet(cs_inputs, tmp_dir / "upload_sheet.png", tile_width=240, tile_height=135)
            img_b64 = base64.b64encode(cs_png.read_bytes()).decode("ascii")
            prompt = (
                f"Hãy xem dải ảnh trích từ video '{req.filename}' và mô tả nội dung chính bằng cả tiếng Việt và tiếng Anh.\n"
                f"Gợi ý bối cảnh trực quan: {', '.join(tags_vi)}.\n"
                'Chỉ trả về JSON hợp lệ: {"summary_vi": "...", "summary_en": "...", "keywords": ["..."]}.'
            )
            try:
                vlm_out = _call_local_vlm_http(endpoint, model_name, prompt, image_b64=img_b64)
                if vlm_out.get("summary_vi"):
                    summary_vi = str(vlm_out["summary_vi"])
                if vlm_out.get("summary_en"):
                    summary_en = str(vlm_out["summary_en"])
                if isinstance(vlm_out.get("keywords"), list) and vlm_out["keywords"]:
                    keywords = [str(k) for k in vlm_out["keywords"][:8]]
                used_vlm = True
            except Exception as exc:
                if req.mode == "vlm":
                    raise RuntimeError(
                        f"Không kết nối được máy chủ VLM cục bộ tại '{endpoint}' (model={model_name}): {exc}"
                    ) from exc
                _LOG.warning("VLM cục bộ không sẵn sàng cho video tải lên (%s), dùng chế độ extractive.", exc)

    suggested_query = (
        matched_context_lines[0][:110] if matched_context_lines else f"{tags_vi[0]}, {tags_vi[1]}"
    )
    return DescribeUploadResponse(
        index=store.version,
        filename=req.filename,
        duration_ms=req.duration_ms,
        frame_count=n_frames,
        mode_used="vlm" if used_vlm else "extractive",
        model_used=model_name if used_vlm else "siglip2-visual-archive-match",
        summary_vi=summary_vi,
        summary_en=summary_en,
        detected_tags_vi=tags_vi,
        detected_tags_en=tags_en,
        keywords=keywords,
        suggested_search_query=suggested_query,
        frame_notes=frame_notes,
        matching_hits=matching_hits,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def search_by_description(
    store: IndexStore,
    req: DescriptionSearchRequest,
    cfg: ExperimentConfig,
    *,
    image_encoder: QueryEncoderProtocol | None = None,
    text_encoder: TextSemanticEncoderProtocol | None = None,
    cache_db_path: Path | None = None,
) -> SearchResponse:
    """Tìm đoạn video từ đoạn mô tả tự do (Mô tả -> Video), hỗ trợ cả đoạn ngắn lẫn đoạn nhiều câu."""
    from sir.search import compute_tiou, search_index

    t0 = time.perf_counter()
    cleaned = _DESC_BOILERPLATE_RE.sub(" ", req.description)
    cleaned = " ".join(cleaned.replace('"', " ").replace("“", " ").replace("”", " ").split()).strip()
    if len(cleaned) < 2:
        cleaned = req.description.strip()

    # Tách thành tối đa 3 câu ngắn có nghĩa nếu người dùng dán đoạn mô tả dài
    raw_sents = [s.strip() for s in re.split(r"[.!?\n;]+", cleaned) if len(s.strip()) >= 8]
    sentences = raw_sents[:3] if len(raw_sents) >= 2 else [cleaned[:320]]

    # Với đoạn mô tả dài tự do (> 100 ký tự hoặc nhiều câu), nới cổng từ chối cứng để tránh trượt vì số/mốc thời gian phụ
    is_long_desc = len(sentences) >= 2 or len(cleaned) > 100
    eff_cfg = (
        cfg.model_copy(
            update={
                "enable_rejection": False,
                "require_number_match": False,
                "enable_temporal_dp": False,
            }
        )
        if is_long_desc
        else cfg
    )
    vids_filter = set(req.restrict_vids) if req.restrict_vids else None

    if len(sentences) == 1:
        base_resp = search_index(
            store,
            sentences[0],
            eff_cfg,
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            k=max(req.k, 5),
            restrict_vids=vids_filter,
        )
        hits_single = list(base_resp.hits)
        q_tokens = {fold_vietnamese_ascii(tok) for tok in extract_content_syllables(cleaned) if len(tok) >= 2}
        cpath = cache_db_path or default_caption_cache_path(store.version)
        if q_tokens and hits_single and cpath.is_file():
            cache = CaptionCacheStore(cpath)
            scored_s: list[tuple[float, SearchHit]] = []
            for h in hits_single:
                bonus = 0.0
                for sc in cache.load_scenes(h.vid):
                    if min(h.end_ms, sc.end_ms) > max(h.start_ms, sc.start_ms):
                        sc_toks = {
                            fold_vietnamese_ascii(tok)
                            for tok in extract_content_syllables(f"{sc.caption_vi} {sc.caption_en}")
                            if len(tok) >= 2
                        }
                        if sc_toks:
                            ov = len(q_tokens & sc_toks) / max(1, min(len(q_tokens), len(sc_toks)))
                            bonus = max(bonus, 0.03 * ov if ov > 0.25 else 0.0)
                scored_s.append((h.score + bonus, h))
            scored_s.sort(key=lambda x: (-x[0], x[1].vid, x[1].start_ms))
            hits_single = [
                h.model_copy(update={"rank": i, "score": round(sc_val, 5)})
                for i, (sc_val, h) in enumerate(scored_s[: req.k], start=1)
            ]
        return base_resp.model_copy(
            update={
                "config_id": "DESC_TO_VIDEO",
                "hits": hits_single[: req.k],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    # Đa câu: hợp nhất RRF trên các đoạn ứng viên từ từng câu mô tả
    merged: list[tuple[float, SearchHit]] = []
    first_resp: SearchResponse | None = None
    for s_idx, sent in enumerate(sentences):
        r = search_index(
            store,
            sent[:280],
            eff_cfg,
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            k=max(req.k, 5),
            restrict_vids=vids_filter,
        )
        if first_resp is None:
            first_resp = r
        sent_w = 1.0 if s_idx == 0 else 0.75
        for h in r.hits:
            bonus = sent_w * (h.score + 0.015 / (20 + h.rank))
            placed = False
            for idx_m, (sc_m, hit_m) in enumerate(merged):
                if hit_m.vid == h.vid and compute_tiou(hit_m.start_ms, hit_m.end_ms, h.start_ms, h.end_ms) >= 0.45:
                    merged[idx_m] = (sc_m + bonus, hit_m if h.score <= hit_m.score else h)
                    placed = True
                    break
            if not placed:
                merged.append((bonus, h))

    # Cộng thưởng nhẹ nếu đoạn mô tả khớp với mô tả cảnh đã lưu đệm trong CaptionCacheStore
    q_tokens = {fold_vietnamese_ascii(tok) for tok in extract_content_syllables(cleaned) if len(tok) >= 2}
    if q_tokens and merged:
        cpath = cache_db_path or default_caption_cache_path(store.version)
        if cpath.is_file():
            cache = CaptionCacheStore(cpath)
            for idx_m, (sc_m, hit_m) in enumerate(merged):
                c_scenes = cache.load_scenes(hit_m.vid)
                best_ov = 0.0
                for sc in c_scenes:
                    if min(hit_m.end_ms, sc.end_ms) > max(hit_m.start_ms, sc.start_ms):
                        sc_toks = {
                            fold_vietnamese_ascii(tok)
                            for tok in extract_content_syllables(f"{sc.caption_vi} {sc.caption_en}")
                            if len(tok) >= 2
                        }
                        if sc_toks:
                            best_ov = max(best_ov, len(q_tokens & sc_toks) / max(1, min(len(q_tokens), len(sc_toks))))
                if best_ov > 0.2:
                    merged[idx_m] = (sc_m + 0.03 * best_ov, hit_m)

    merged.sort(key=lambda x: (-x[0], x[1].vid, x[1].start_ms))
    final_hits: list[SearchHit] = []
    for rank_i, (sc_m, h) in enumerate(merged[: req.k], start=1):
        final_hits.append(h.model_copy(update={"rank": rank_i, "score": round(sc_m, 5)}))

    assert first_resp is not None
    return first_resp.model_copy(
        update={
            "status": "ok" if final_hits else "no_match",
            "config_id": "DESC_TO_VIDEO",
            "clauses": sentences,
            "diagnostic_reason": "ok" if final_hits else "no_candidates",
            "hits": final_hits,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinh mô tả 2 tầng (cảnh + chương) cho video trong chỉ mục SIR")
    parser.add_argument("--index", default="index/ext-vn-24")
    parser.add_argument("--vid", default="", help="Mã video cụ thể (để trống để chạy tất cả video trong chỉ mục)")
    parser.add_argument("--mode", choices=["auto", "extractive", "vlm"], default="extractive")
    parser.add_argument("--vlm-endpoint", default="")
    parser.add_argument("--vlm-model", default="qwen2.5vl:3b")
    parser.add_argument("--out-jsonl", default="", help="Xuất thêm bản ghi CAPTION JSONL tùy chọn")
    args = parser.parse_args()

    store = IndexStore.open(args.index)
    try:
        vids = [args.vid.strip()] if args.vid.strip() else sorted(store.videos.keys())
        req = DescribeVideoRequest(
            mode=args.mode,
            vlm_endpoint=args.vlm_endpoint or None,
            vlm_model=args.vlm_model,
            force_refresh=True,
        )
        caption_lines: list[str] = []
        for v_id in vids:
            desc = describe_video(store, v_id, req, project_root=Path(__file__).resolve().parent.parent)
            print(f"[{v_id}] mode={desc.mode_used} scenes={len(desc.scenes)} chapters={len(desc.chapters)} ({desc.elapsed_ms} ms)")
            for sc in desc.scenes:
                caption_lines.append(
                    json.dumps(
                        {
                            "vid": sc.vid,
                            "kind": "CAPTION",
                            "start_ms": sc.start_ms,
                            "end_ms": sc.end_ms,
                            "text": f"{sc.caption_vi} {sc.caption_en}".strip(),
                            "conf": 0.9,
                        },
                        ensure_ascii=False,
                    )
                )
        if args.out_jsonl:
            out_p = Path(args.out_jsonl)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text("\n".join(caption_lines) + ("\n" if caption_lines else ""), encoding="utf-8")
            print(f"Đã ghi {len(caption_lines)} bản ghi CAPTION ra {out_p}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
