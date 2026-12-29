"""Dựng chỉ mục nâng tầng `index/bilingual-so400m-vlm` bằng `SigLIP2-SO400M-384` (1152d)
kết hợp mô tả cảnh sinh trực tiếp từ VLM `Qwen2.5-VL-7B-Instruct` (4-bit NF4 trên RTX 2070 8 GB VRAM).

Pipeline chạy cô lập VRAM theo từng bước và có lưu điểm dừng (`runs/vlm_captions_qwen25vl.jsonl`):
- Sinh mô tả cảnh: `Qwen2.5-VL-7B-Instruct` 4-bit đọc dải ảnh contact sheet của từng cảnh
  trên đủ 30 video (`EXT01–EXT24` + `EN01–EN06`) để tạo `caption_vi` và `caption_en` thực tế.
- Mã hóa hình ảnh: trích vector toàn bộ 2.971 khung hình 1 fps bằng `google/siglip2-so400m-patch14-384` (FP16).
- Ghi chỉ mục: nhúng cả lời thoại `ASR` lẫn mô tả `CAPTION` bằng `intfloat/multilingual-e5-base`,
  ghi nguyên tử `index/bilingual-so400m-vlm` (30 video) và bản đối chứng 24 video `runs/ext-vn-24-so400m-vlm`,
  đồng thời nạp sẵn mô tả VLM vào `CaptionCacheStore` để giao diện hiển thị tức thì.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import gc
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.contact_sheet import format_mm_ss, render_contact_sheet
from sir.contracts import SceneCaptionRecord, VideoDescriptionResponse
from sir.describe import (
    CaptionCacheStore,
    _extract_actions,
    _extract_entities,
    _is_clean_asr_snippet,
    _is_clean_ocr_snippet,
    _parse_vlm_json,
    _segment_chapters,
    default_caption_cache_path,
    group_shots_into_scenes,
)
from sir.drive_media import get_external_media_cache_dir
from sir.encoders import (
    SIGLIP2_SO400M_MODEL_ID,
    Siglip2Encoder,
    VietnameseTextEncoder,
    l2_normalize_rows,
)
from sir.storage import (
    FrameRecord,
    IndexStore,
    RawEvidenceRecord,
    ShotRecord,
    VideoRecord,
    build_index_atomic,
    indexable_semantic_records,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VLM_MODEL = "unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit"
FALLBACK_VLM_MODEL = "unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit"
MULTILINGUAL_TEXT_MODEL = "intfloat/multilingual-e5-base"


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_vlm(model_id: str):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    # Tải trực tiếp trọng số 4-bit NF4 trên RTX 2070 (8 GB VRAM) với bộ xử lý ảnh giới hạn pixel gọn nhẹ
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(
        model_id,
        min_pixels=128 * 28 * 28,
        max_pixels=320 * 28 * 28,
    )
    kwargs: dict[str, Any] = {
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "dtype": torch.float16,
    }
    if "bnb-4bit" not in model_id.lower():
        kwargs["quantization_config"] = bnb_cfg
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    model.eval()
    for mod in model.modules():
        if hasattr(mod, "compute_dtype") and mod.compute_dtype == torch.bfloat16:
            mod.compute_dtype = torch.float16
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    vram_mb = torch.cuda.memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    print(f"[VLM] Đã nạp {model_id} trên cuda:0 | VRAM={vram_mb:.0f} MiB", flush=True)
    return model, processor


def _caption_contact_sheet(
    model: Any,
    processor: Any,
    image_path: Path,
    *,
    vid: str,
    s_ms: int,
    e_ms: int,
    asr_hint: str,
    ocr_hint: str,
) -> tuple[str, str]:
    import torch
    from PIL import Image

    prompt = (
        f"You are analyzing a chronological 4-frame contact sheet strip from video {vid} [{format_mm_ss(s_ms)}-{format_mm_ss(e_ms)}]. "
        "Describe ONLY what is visually observable in the frames: people, clothing colors, headgear/gloves/objects, "
        "vehicles, actions, setting (market, street, office, stage, museum, river, sky, submarine, etc.), and camera angle. "
        "Do NOT invent numbers, codes, or dates that are not clearly visible. "
        f"Optional context (for disambiguation only): ASR='{asr_hint[:120]}' | OCR='{ocr_hint[:80]}'.\n"
        'Return strict JSON with 1 concise sentence (max 30 words) per language: {"caption_vi": "...", "caption_en": "..."}.'
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path)},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with Image.open(image_path) as im:
        pil_im = im.convert("RGB").copy()

    inputs = processor(text=[text_prompt], images=[pil_im], padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        gen_ids = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
        )
    trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
    raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
    del inputs, gen_ids, trimmed
    try:
        parsed = _parse_vlm_json(raw_out)
        cap_vi = " ".join(str(parsed.get("caption_vi") or "").split()).strip()
        cap_en = " ".join(str(parsed.get("caption_en") or "").split()).strip()
        if cap_vi or cap_en:
            return cap_vi or cap_en, cap_en or cap_vi
    except Exception:
        pass
    clean = " ".join(raw_out.replace("```json", "").replace("```", "").split()).strip()[:260]
    return clean, clean


def _load_checkpoint(ckpt_path: Path) -> dict[str, list[dict[str, Any]]]:
    by_vid: dict[str, list[dict[str, Any]]] = {}
    if not ckpt_path.is_file():
        return by_vid
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        by_vid.setdefault(rec["vid"], []).append(rec)
    return by_vid


def run_vlm_captioning_phase(
    base_store: IndexStore,
    thumbs_dir: Path,
    ckpt_path: Path,
    *,
    vlm_model_id: str,
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    by_vid = _load_checkpoint(ckpt_path)

    # Nạp ASR/OCR sẵn từ chỉ mục nền để cung cấp gợi ý ngữ cảnh
    asr_by_vid: dict[str, list[tuple[int, int, str]]] = {}
    ocr_by_vid: dict[str, list[tuple[int, int, str]]] = {}
    with closing(base_store.connect_ro()) as conn:
        for r in conn.execute("SELECT vid, kind, start_ms, end_ms, raw_text FROM evidence ORDER BY start_ms ASC"):
            tup = (int(r["start_ms"]), int(r["end_ms"]), str(r["raw_text"]).strip())
            if r["kind"] == "ASR":
                asr_by_vid.setdefault(r["vid"], []).append(tup)
            elif r["kind"] == "OCR":
                ocr_by_vid.setdefault(r["vid"], []).append(tup)

    pending_vids = [v for v in sorted(base_store.videos.keys()) if v not in by_vid]
    used_model = vlm_model_id
    if not pending_vids:
        print(f"[VLM] Đã có đủ điểm dừng caption cho cả {len(by_vid)} video tại {ckpt_path}")
        return by_vid, used_model

    print(f"[VLM] Nạp mô hình {vlm_model_id} cho {len(pending_vids)} video chưa có caption...")
    try:
        model, processor = _load_vlm(vlm_model_id)
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and vlm_model_id != FALLBACK_VLM_MODEL:
            print(f"[VLM] 7B vượt VRAM 8 GB ({exc}), chuyển sang {FALLBACK_VLM_MODEL}...")
            _clear_cuda()
            used_model = FALLBACK_VLM_MODEL
            model, processor = _load_vlm(used_model)
        else:
            raise

    t_all = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            for v_idx, vid in enumerate(pending_vids, start=1):
                t_v = time.perf_counter()
                is_silent = len(asr_by_vid.get(vid, [])) == 0 and len(ocr_by_vid.get(vid, [])) <= 4
                # Video thuần hình ảnh (như EXT16, EXT17, EXT19, EXT20, EXT21, EXT24) chia cảnh mịn hơn để không sót chi tiết nhỏ
                grouped = group_shots_into_scenes(
                    base_store,
                    vid,
                    merge_cosine_threshold=0.92 if is_silent else 0.87,
                    min_scene_ms=4000 if is_silent else 6000,
                    max_scene_ms=12000 if is_silent else 28000,
                    max_scenes=14 if is_silent else 8,
                )
                frames_v = base_store.frames_by_vid.get(vid, [])
                vid_records: list[dict[str, Any]] = []
                for sc_i, (s_ms, e_ms, _) in enumerate(grouped):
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
                    cs_inputs = [(thumbs_dir / f[2].lstrip("/"), f[1], "") for f in picked]
                    sheet_p = render_contact_sheet(
                        cs_inputs,
                        tmp_dir / f"{vid}_{sc_i:02d}.png",
                        tile_width=224,
                        tile_height=126,
                    )
                    asr_hint = " ".join(
                        txt for (a_s, a_e, txt) in asr_by_vid.get(vid, []) if min(e_ms, a_e) > max(s_ms, a_s)
                    )
                    ocr_hint = " | ".join(
                        dict.fromkeys(
                            txt for (o_s, o_e, txt) in ocr_by_vid.get(vid, []) if min(e_ms, o_e) > max(s_ms, o_s)
                        )
                    )
                    cap_vi, cap_en = _caption_contact_sheet(
                        model,
                        processor,
                        sheet_p,
                        vid=vid,
                        s_ms=s_ms,
                        e_ms=e_ms,
                        asr_hint=asr_hint,
                        ocr_hint=ocr_hint,
                    )
                    vid_records.append(
                        {
                            "vid": vid,
                            "scene_id": sc_i,
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "caption_vi": cap_vi,
                            "caption_en": cap_en,
                            "model_id": used_model,
                            "thumb_rels": [f[2].lstrip("/") for f in picked],
                        }
                    )
                with ckpt_path.open("a", encoding="utf-8") as f:
                    for rec in vid_records:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                by_vid[vid] = vid_records
                _clear_cuda()
                print(
                    f"[VLM {v_idx:02d}/{len(pending_vids)}] {vid}: {len(vid_records)} scenes "
                    f"({time.perf_counter() - t_v:.1f}s) | sample_vi={vid_records[0]['caption_vi'][:75]!r}",
                    flush=True,
                )
    finally:
        del model, processor
        _clear_cuda()
        print(f"[VLM] Hoàn tất sinh caption sau {time.perf_counter() - t_all:.1f}s (đã giải phóng VRAM).")

    return by_vid, used_model


def populate_vlm_caption_cache(
    store: IndexStore,
    captions_by_vid: dict[str, list[dict[str, Any]]],
    *,
    vlm_model_id: str,
) -> None:
    """Ghi sẵn kết quả VLM thật vào `CaptionCacheStore` để giao diện `Video → Mô tả` hiển thị tức thì."""
    cache = CaptionCacheStore(default_caption_cache_path(store.version))
    asr_by_vid: dict[str, list[tuple[int, int, str]]] = {}
    ocr_by_vid: dict[str, list[tuple[int, int, str]]] = {}
    with closing(store.connect_ro()) as conn:
        for r in conn.execute("SELECT vid, kind, start_ms, end_ms, raw_text FROM evidence ORDER BY start_ms ASC"):
            tup = (int(r["start_ms"]), int(r["end_ms"]), str(r["raw_text"]).strip())
            if r["kind"] == "ASR":
                asr_by_vid.setdefault(r["vid"], []).append(tup)
            elif r["kind"] == "OCR":
                ocr_by_vid.setdefault(r["vid"], []).append(tup)

    for vid, vrec in store.videos.items():
        raw_scenes = sorted(captions_by_vid.get(vid, []), key=lambda x: x["scene_id"])
        if not raw_scenes:
            continue
        frames_v = store.frames_by_vid.get(vid, [])
        scenes: list[SceneCaptionRecord] = []
        scene_vecs: list[np.ndarray] = []
        for rs in raw_scenes:
            s_ms, e_ms = int(rs["start_ms"]), int(rs["end_ms"])
            fids = [fid for (fid, pts, _) in frames_v if s_ms <= pts < e_ms]
            if not fids and frames_v:
                mid = (s_ms + e_ms) // 2
                fids = [min(frames_v, key=lambda f: abs(f[1] - mid))[0]]
            s_vec = l2_normalize_rows(np.mean(np.asarray(store.vectors[fids], dtype=np.float32), axis=0))
            scene_vecs.append(s_vec)
            seg_asr = " ".join(
                txt for (a_s, a_e, txt) in asr_by_vid.get(vid, []) if min(e_ms, a_e) > max(s_ms, a_s)
            ).strip()
            seg_ocr = " | ".join(
                dict.fromkeys(
                    txt for (o_s, o_e, txt) in ocr_by_vid.get(vid, []) if min(e_ms, o_e) > max(s_ms, o_s)
                )
            ).strip()
            thumb_urls = [f"/thumb/{store.version}/{rel}" for rel in rs.get("thumb_rels", [])]
            scenes.append(
                SceneCaptionRecord(
                    scene_id=int(rs["scene_id"]),
                    vid=vid,
                    start_ms=s_ms,
                    end_ms=e_ms,
                    caption_vi=str(rs["caption_vi"]),
                    caption_en=str(rs["caption_en"]),
                    actions=_extract_actions(seg_asr or str(rs["caption_vi"]), seg_ocr),
                    entities=_extract_entities(f"{seg_ocr} {seg_asr} {rs['caption_vi']}"),
                    asr_text=seg_asr,
                    ocr_text=seg_ocr,
                    source="vlm",
                    keyframe_thumbs=thumb_urls,
                )
            )
        chapters = _segment_chapters(scenes, scene_vecs)
        clean_asr = [t for (_, _, t) in asr_by_vid.get(vid, []) if _is_clean_asr_snippet(t)]
        clean_ocr: list[str] = []
        for (_, _, t) in ocr_by_vid.get(vid, []):
            if _is_clean_ocr_snippet(t) and t not in clean_ocr:
                clean_ocr.append(t)
        key_speech = " ".join(clean_asr[:2])[:180].strip() or (clean_ocr[0][:100].strip() if clean_ocr else "")
        vis_vi = " ".join(sc.caption_vi for sc in scenes[:2])[:260].strip()
        vis_en = " ".join(sc.caption_en for sc in scenes[:2])[:260].strip()
        sum_vi = f"Video {vid} dài {format_mm_ss(vrec.duration_ms)}, gồm {len(scenes)} cảnh mô tả bởi Qwen2.5-VL."
        if key_speech:
            sum_vi += f' Nội dung chính: "{key_speech}".'
        if vis_vi:
            sum_vi += f" Hình ảnh: {vis_vi}"
        sum_en = f"Video {vid} ({format_mm_ss(vrec.duration_ms)}), {len(scenes)} Qwen2.5-VL captioned scenes."
        if key_speech:
            sum_en += f' Key transcript: "{key_speech}".'
        if vis_en:
            sum_en += f" Visuals: {vis_en}"
        cache.save(
            VideoDescriptionResponse(
                index=store.version,
                vid=vid,
                duration_ms=vrec.duration_ms,
                mode_used="vlm",
                model_used=vlm_model_id,
                cached=False,
                summary_vi=sum_vi,
                summary_en=sum_en,
                chapters=chapters,
                scenes=scenes,
                elapsed_ms=0.0,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Dựng chỉ mục SigLIP2-SO400M-384 + Qwen2.5-VL 4-bit")
    parser.add_argument("--source-index", default="index/bilingual-vi-en")
    parser.add_argument("--out-index", default="index/bilingual-so400m-vlm")
    parser.add_argument("--ext24-out-index", default="runs/ext-vn-24-so400m-vlm")
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    parser.add_argument("--caption-ckpt", default="runs/vlm_captions_qwen25vl.jsonl")
    parser.add_argument("--vecs-cache", default="runs/so400m_384_vectors.f32.npy")
    args = parser.parse_args()

    thumbs_dir = get_external_media_cache_dir() / "thumbs"
    if not thumbs_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh thu nhỏ: {thumbs_dir}")

    base_store = IndexStore.open(ROOT / args.source_index, verify_hashes=True)
    try:
        # Đọc sẵn toàn bộ siêu dữ liệu video, shots, frames và ASR/OCR từ chỉ mục song ngữ chuẩn
        videos: list[VideoRecord] = [base_store.videos[v] for v in sorted(base_store.videos.keys())]
        shots: list[ShotRecord] = [
            ShotRecord(vid, s, e)
            for vid in sorted(base_store.shots_by_vid.keys())
            for (s, e) in base_store.shots_by_vid[vid]
        ]
        frames: list[FrameRecord] = []
        frame_paths: list[Path] = []
        for fid in range(base_store.vectors.shape[0]):
            vid, pts_ms, thumb_rel = base_store.frame_lookup[fid]
            frames.append(FrameRecord(vid=vid, pts_ms=pts_ms, thumb_rel=thumb_rel))
            fp = thumbs_dir / thumb_rel.lstrip("/")
            if not fp.is_file():
                raise FileNotFoundError(f"Thiếu ảnh khung hình: {fp}")
            frame_paths.append(fp)

        base_evidences: list[RawEvidenceRecord] = []
        with closing(base_store.connect_ro()) as conn:
            for r in conn.execute(
                "SELECT vid, kind, start_ms, end_ms, raw_text, conf, bbox_json, lang FROM evidence WHERE kind IN ('ASR', 'OCR') ORDER BY id ASC"
            ):
                base_evidences.append(
                    RawEvidenceRecord(
                        vid=r["vid"],
                        kind=r["kind"],
                        start_ms=int(r["start_ms"]),
                        end_ms=int(r["end_ms"]),
                        raw_text=str(r["raw_text"]),
                        conf=float(r["conf"]),
                        bbox=json.loads(r["bbox_json"]) if r["bbox_json"] else None,
                        lang=str(r["lang"] or ""),
                    )
                )

        # Chạy VLM Qwen2.5-VL 4-bit sinh mô tả cảnh song ngữ thực tế cho cả 30 video
        captions_by_vid, used_vlm_model = run_vlm_captioning_phase(
            base_store, thumbs_dir, ROOT / args.caption_ckpt, vlm_model_id=args.vlm_model
        )
    finally:
        base_store.close()

    # Mã hóa toàn bộ 2.971 khung hình bằng SigLIP2-SO400M-384 (1152 chiều, FP16)
    vecs_cache = ROOT / args.vecs_cache
    vecs_cache.parent.mkdir(parents=True, exist_ok=True)
    if vecs_cache.is_file():
        so400m_vecs = np.load(vecs_cache).astype(np.float32)
        if so400m_vecs.shape != (len(frames), 1152):
            so400m_vecs = None
    else:
        so400m_vecs = None

    if so400m_vecs is None:
        print(f"[SO400M] Mã hóa {len(frame_paths)} khung hình bằng {SIGLIP2_SO400M_MODEL_ID} (FP16)...")
        t_v0 = time.perf_counter()
        siglip_hi = Siglip2Encoder(model_id=SIGLIP2_SO400M_MODEL_ID)
        so400m_vecs = siglip_hi.encode_images(frame_paths, batch_size=8)
        np.save(vecs_cache, so400m_vecs)
        print(f"[SO400M] Xong shape={so400m_vecs.shape} sau {time.perf_counter() - t_v0:.1f}s")
        del siglip_hi
        _clear_cuda()
    else:
        print(f"[SO400M] Tải lại vector đã đệm {so400m_vecs.shape} từ {vecs_cache}")

    # Gộp bản ghi CAPTION song ngữ từ VLM (dùng dấu phân cách || để vừa khớp FTS5/E5 vừa tách lại được VI/EN)
    caption_evidences: list[RawEvidenceRecord] = []
    for vid in sorted(captions_by_vid.keys()):
        for rec in sorted(captions_by_vid[vid], key=lambda x: int(x["scene_id"])):
            cap_vi = str(rec["caption_vi"]).strip()
            cap_en = str(rec["caption_en"]).strip()
            txt = f"{cap_vi} || {cap_en}".strip(" |")
            if txt:
                caption_evidences.append(
                    RawEvidenceRecord(
                        vid=vid,
                        kind="CAPTION",
                        start_ms=int(rec["start_ms"]),
                        end_ms=int(rec["end_ms"]),
                        raw_text=txt,
                        conf=0.9,
                        lang="mixed",
                    )
                )

    all_evidences = base_evidences + caption_evidences

    # Nhúng cả ASR và CAPTION bằng intfloat/multilingual-e5-base
    print(f"[E5] Nhúng ngữ nghĩa ASR + VLM CAPTION bằng {MULTILINGUAL_TEXT_MODEL}...")
    txt_enc = VietnameseTextEncoder(model_id=MULTILINGUAL_TEXT_MODEL)
    sem_records_30 = indexable_semantic_records(all_evidences)
    sem_vecs_30 = txt_enc.encode_texts([r.raw_text for r in sem_records_30], batch_size=32)

    out_30 = ROOT / args.out_index
    build_index_atomic(
        out_30,
        version=out_30.name,
        split="ext",
        encoder_id=SIGLIP2_SO400M_MODEL_ID,
        videos=videos,
        frames=frames,
        frame_vectors=so400m_vecs,
        evidences=all_evidences,
        shots=shots,
        text_encoder_id=MULTILINGUAL_TEXT_MODEL,
        asr_text_vectors=sem_vecs_30,
    )
    st_30 = IndexStore.open(out_30, verify_hashes=True)
    try:
        populate_vlm_caption_cache(st_30, captions_by_vid, vlm_model_id=used_vlm_model)
        print(f"[DONE] Đã dựng {out_30} | counts={st_30.manifest['counts']} | dim={st_30.dim}")
    finally:
        st_30.close()

    # Dựng thêm bản đối chứng 24 video Ext-VN-24 (trong runs/) để đo so sánh công bằng với Base-224
    if args.ext24_out_index:
        ext24_vids = {v.vid for v in videos if v.vid.startswith("EXT")}
        keep_idx = [i for i, f in enumerate(frames) if f.vid in ext24_vids]
        frames_24 = [frames[i] for i in keep_idx]
        vecs_24 = so400m_vecs[keep_idx]
        videos_24 = [v for v in videos if v.vid in ext24_vids]
        shots_24 = [s for s in shots if s.vid in ext24_vids]
        evs_24 = [e for e in all_evidences if e.vid in ext24_vids]
        sem_records_24 = indexable_semantic_records(evs_24)
        sem_vecs_24 = txt_enc.encode_texts([r.raw_text for r in sem_records_24], batch_size=32)
        out_24 = ROOT / args.ext24_out_index
        build_index_atomic(
            out_24,
            version="ext-vn-24-so400m-vlm",
            split="ext",
            encoder_id=SIGLIP2_SO400M_MODEL_ID,
            videos=videos_24,
            frames=frames_24,
            frame_vectors=vecs_24,
            evidences=evs_24,
            shots=shots_24,
            text_encoder_id=MULTILINGUAL_TEXT_MODEL,
            asr_text_vectors=sem_vecs_24,
        )
        print(f"[DONE] Đã dựng bản đối chứng 24 video: {out_24}")

    del txt_enc
    _clear_cuda()


if __name__ == "__main__":
    main()
