"""Dựng chỉ mục kiểm định độc lập `index/heldout-30` (30 video công khai mới hoàn toàn HO01-HO30).

Pipeline đa phương thức thực tế (cô lập VRAM từng pha và lưu điểm dừng):
1. Dò ranh giới cảnh `PySceneDetect`, nạp ảnh 1 fps từ bộ đệm ngoài Git, tách WAV 16 kHz mono (nếu có tiếng).
2. Nhận dạng lời nói `Silero-VAD`:
   - Video tiếng Việt (`HO01`, `HO04-HO16`): `mad1999/pho-whisper-small-ct2` (`language="vi"`).
   - Video tiếng Anh / song ngữ / môi trường (`HO02-HO03`, `HO17-HO30`): `Systran/faster-whisper-small` (`language="auto"`).
3. Quét chữ trên hình `PP-OCRv5` (qua `.venv-ocr`, bước 2 giây) kết hợp tinh chỉnh dấu `VietOCR`.
4. Mã hóa khung hình bằng `google/siglip2-base-patch16-224` (768d) và lời thoại bằng `intfloat/multilingual-e5-base`,
   ghi nguyên tử ra `index/heldout-30` và kiểm tra toàn vẹn SHA-256.
5. (Tùy chọn mặc định) Mã hóa thêm tầng cao `google/siglip2-so400m-patch14-384` (1152d FP16)
   ra `runs/heldout-30-so400m` để đối chiếu không cần chỉnh trọng số giữa hai tầng mô hình hình ảnh.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sir.drive_media import get_external_media_cache_dir
from sir.encoders import (
    PHOWHISPER_CT2_MODEL_ID,
    SIGLIP2_MODEL_ID,
    SIGLIP2_SO400M_MODEL_ID,
    Siglip2Encoder,
    SileroPhoWhisperTranscriber,
    VietnameseTextEncoder,
    detect_shots_pyscenedetect,
    refine_ocr_records_with_vietocr,
)
from sir.ingest import (
    extract_frames_1fps_with_pts,
    extract_wav_16k_mono,
    load_evidence_jsonl,
    probe_media_info,
)
from sir.storage import (
    FrameRecord,
    IndexStore,
    RawEvidenceRecord,
    ShotRecord,
    VideoRecord,
    build_index_atomic,
    indexable_asr_records,
    sha256_file,
)


MULTILINGUAL_TEXT_MODEL_ID = "intfloat/multilingual-e5-base"
AUTO_WHISPER_CT2_ID = "Systran/faster-whisper-small"

# Video có lời thuyết minh / hội thoại thuần tiếng Việt dùng PhoWhisper-small; các video tiếng Anh hoặc đa ngôn ngữ dùng faster-whisper-small (auto)
VI_PHOWHISPER_VIDS = {
    "HO04",
    "HO05",
    "HO06",
    "HO07",
    "HO08",
    "HO09",
    "HO10",
    "HO11",
    "HO12",
    "HO13",
    "HO14",
    "HO15",
    "HO16",
}


def _clear_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def build_heldout30_indexes(
    project_root: Path,
    *,
    manifest_csv: Path,
    out_dir: Path,
    so400m_out_dir: Path | None,
    ocr_stride: int = 2,
) -> tuple[Path, Path | None]:
    cache_dir = get_external_media_cache_dir()
    thumbs_dir = cache_dir / "thumbs"
    work_cache = cache_dir / ".cache_heldout30"
    wavs_dir = work_cache / "wav16k"
    work_cache.mkdir(parents=True, exist_ok=True)
    wavs_dir.mkdir(parents=True, exist_ok=True)

    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 30:
        raise RuntimeError(f"Cần đủ 30 video trong {manifest_csv}, hiện có {len(rows)}")

    t_all = time.perf_counter()
    print(f"[1/6] Dò cảnh, nạp ảnh 1 fps và tách WAV cho {len(rows)} video heldout-30...", flush=True)
    videos: list[VideoRecord] = []
    shots: list[ShotRecord] = []
    frames: list[FrameRecord] = []
    thumb_paths: list[Path] = []
    audio_meta: dict[str, tuple[int, Path]] = {}

    for idx, row in enumerate(rows, start=1):
        vid = row["vid"].strip()
        rel_path = row["rel_path"].strip()
        play_mp4 = cache_dir / rel_path
        if not play_mp4.is_file():
            raise FileNotFoundError(f"Thiếu {play_mp4}. Hãy chạy scripts/build_heldout30_corpus.py trước.")
        info = probe_media_info(play_mp4)
        sha = sha256_file(play_mp4)
        videos.append(
            VideoRecord(
                vid=vid,
                rel_path=rel_path,
                duration_ms=info.duration_ms,
                source_group=row["source_group"].strip(),
                split=row["split"].strip().lower(),
                rights=row["rights"].strip(),
                sha256=sha,
            )
        )
        v_shots = detect_shots_pyscenedetect(play_mp4, vid, info.duration_ms)
        shots.extend(v_shots)

        extracted = extract_frames_1fps_with_pts(play_mp4, vid, thumbs_dir, fps=1.0)
        for jpg_path, pts_ms, rel_name in extracted:
            frames.append(FrameRecord(vid=vid, pts_ms=pts_ms, thumb_rel=rel_name))
            thumb_paths.append(jpg_path)

        if info.has_audio:
            wav_file = wavs_dir / f"{vid}_{sha[:10]}.wav"
            if not wav_file.is_file():
                extract_wav_16k_mono(play_mp4, wav_file)
            audio_meta[vid] = (info.audio_stream_start_ms, wav_file)
        print(
            f"  [{idx:02d}/30] {vid}: {info.duration_ms/1000:.1f}s | shots={len(v_shots)} | "
            f"frames={len(extracted)} | audio={info.has_audio}",
            flush=True,
        )

    # Pha 2: ASR có điểm dừng theo hai nhóm (PhoWhisper VI và faster-whisper auto)
    print("[2/6] Nhận dạng lời nói (Silero-VAD + PhoWhisper-small / faster-whisper-small)...", flush=True)
    asr_cache = work_cache / "asr_heldout30.jsonl"
    asr_done_file = work_cache / "asr_done_vids.json"
    done_asr_vids: set[str] = (
        set(json.loads(asr_done_file.read_text(encoding="utf-8"))) if asr_done_file.is_file() else set()
    )
    cached_asr = load_evidence_jsonl(asr_cache, expected_kind="ASR") if asr_cache.is_file() else []

    def _run_asr_group(group_vids: list[str], model_id: str, lang_mode: str) -> None:
        todo = [v for v in group_vids if v in audio_meta and v not in done_asr_vids]
        if not todo:
            return
        print(f"  -> ASR nhóm {lang_mode} ({model_id}) cho {len(todo)} video: {todo}", flush=True)
        transcriber = SileroPhoWhisperTranscriber(model_id=model_id)
        try:
            with asr_cache.open("a", encoding="utf-8") as f_asr:
                for vid in todo:
                    aud_offset, wav_file = audio_meta[vid]
                    recs = transcriber.transcribe_wav(wav_file, vid, aud_offset, language=lang_mode)
                    print(
                        f"     {vid}: {len(recs)} đoạn ASR (langs={sorted({r.lang or lang_mode for r in recs})})",
                        flush=True,
                    )
                    for nr in recs:
                        f_asr.write(
                            json.dumps(
                                {
                                    "vid": nr.vid,
                                    "kind": "ASR",
                                    "start_ms": nr.start_ms,
                                    "end_ms": nr.end_ms,
                                    "text": nr.raw_text,
                                    "conf": nr.conf,
                                    "lang": nr.lang or ("vi" if lang_mode == "vi" else "en"),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    f_asr.flush()
                    cached_asr.extend(recs)
                    done_asr_vids.add(vid)
                    asr_done_file.write_text(json.dumps(sorted(done_asr_vids)), encoding="utf-8")
        finally:
            del transcriber
            _clear_cuda()

    vi_group = [v.vid for v in videos if v.vid in VI_PHOWHISPER_VIDS]
    auto_group = [v.vid for v in videos if v.vid not in VI_PHOWHISPER_VIDS]
    _run_asr_group(vi_group, PHOWHISPER_CT2_MODEL_ID, "vi")
    _run_asr_group(auto_group, AUTO_WHISPER_CT2_ID, "auto")
    # Đánh dấu hoàn tất cả các video không có luồng âm thanh
    for v in videos:
        if v.vid not in audio_meta:
            done_asr_vids.add(v.vid)
    asr_done_file.write_text(json.dumps(sorted(done_asr_vids)), encoding="utf-8")

    # Pha 3: OCR (PP-OCRv5 trong .venv-ocr + VietOCR)
    print(f"[3/6] Quét OCR (PP-OCRv5 stride={ocr_stride} + VietOCR) cho 30 video...", flush=True)
    ocr_cache = work_cache / "ocr_heldout30.jsonl"
    ocr_done_file = work_cache / "ocr_done_vids.json"
    done_ocr_vids: set[str] = (
        set(json.loads(ocr_done_file.read_text(encoding="utf-8"))) if ocr_done_file.is_file() else set()
    )
    cached_ocr = load_evidence_jsonl(ocr_cache, expected_kind="OCR") if ocr_cache.is_file() else []
    missing_ocr_vids = sorted({v.vid for v in videos} - done_ocr_vids)
    if missing_ocr_vids:
        ocr_py = project_root / ".venv-ocr" / "Scripts" / "python.exe"
        ocr_script = project_root / "scripts" / "ocr_worker.py"
        det_out = work_cache / "ocr_det_heldout30.jsonl"
        subprocess.run(
            [
                str(ocr_py),
                str(ocr_script),
                "--frames-dir",
                str(thumbs_dir),
                "--out",
                str(det_out),
                "--stride",
                str(ocr_stride),
                "--only-vids",
                ",".join(missing_ocr_vids),
            ],
            check=True,
        )
        raw_det = [r for r in load_evidence_jsonl(det_out, expected_kind="OCR") if r.vid in set(missing_ocr_vids)]
        refined = refine_ocr_records_with_vietocr(raw_det, thumbs_dir)
        with ocr_cache.open("a", encoding="utf-8") as f_ocr:
            for nr in refined:
                lang_guess = "vi" if nr.vid in VI_PHOWHISPER_VIDS else "en"
                f_ocr.write(
                    json.dumps(
                        {
                            "vid": nr.vid,
                            "kind": "OCR",
                            "start_ms": nr.start_ms,
                            "end_ms": nr.end_ms,
                            "text": nr.raw_text,
                            "conf": nr.conf,
                            "bbox": nr.bbox,
                            "lang": lang_guess,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        cached_ocr.extend(refined)
        done_ocr_vids.update(missing_ocr_vids)
        ocr_done_file.write_text(json.dumps(sorted(done_ocr_vids)), encoding="utf-8")
        _clear_cuda()

    all_evidences = [
        RawEvidenceRecord(
            vid=r.vid,
            kind=r.kind,
            start_ms=r.start_ms,
            end_ms=r.end_ms,
            raw_text=r.raw_text,
            conf=r.conf,
            bbox=r.bbox,
            lang=r.lang or ("vi" if r.vid in VI_PHOWHISPER_VIDS else "en"),
        )
        for r in (cached_asr + cached_ocr)
    ]

    # Pha 4: Nhúng lời thoại đa ngôn ngữ bằng multilingual-e5-base
    print(f"[4/6] Nhúng ngữ nghĩa lời thoại ({MULTILINGUAL_TEXT_MODEL_ID})...", flush=True)
    asr_only = indexable_asr_records(all_evidences)
    t_enc = VietnameseTextEncoder(model_id=MULTILINGUAL_TEXT_MODEL_ID)
    asr_vecs = t_enc.encode_texts([e.raw_text for e in asr_only], is_query=False)
    del t_enc
    _clear_cuda()

    # Pha 5: Mã hóa hình ảnh Base-224 và ghi nguyên tử index/heldout-30
    print(f"[5/6] Mã hóa {len(thumb_paths)} khung hình bằng {SIGLIP2_MODEL_ID} -> {out_dir}...", flush=True)
    base_vec_cache = work_cache / "base224_vectors.f32.npy"
    base_vecs = None
    if base_vec_cache.is_file():
        arr = np.load(base_vec_cache).astype(np.float32)
        if arr.shape == (len(thumb_paths), 768):
            base_vecs = arr
    if base_vecs is None:
        siglip_base = Siglip2Encoder(model_id=SIGLIP2_MODEL_ID)
        base_vecs = siglip_base.encode_images(thumb_paths, batch_size=16)
        np.save(base_vec_cache, base_vecs)
        del siglip_base
        _clear_cuda()

    built_base = build_index_atomic(
        out_dir,
        version=out_dir.name,
        split="ext",
        encoder_id=SIGLIP2_MODEL_ID,
        videos=videos,
        frames=frames,
        frame_vectors=base_vecs,
        evidences=all_evidences,
        shots=shots,
        text_encoder_id=MULTILINGUAL_TEXT_MODEL_ID,
        asr_text_vectors=asr_vecs,
    )
    st_base = IndexStore.open(built_base, verify_hashes=True)
    print(f"[OK] Đã dựng và kiểm tra {out_dir.name}: {st_base.manifest['counts']}", flush=True)
    st_base.close()

    # Pha 6: Bản đối chứng SO400M-384 (1152d FP16) lưu tại runs/heldout-30-so400m
    built_so: Path | None = None
    if so400m_out_dir is not None:
        print(
            f"[6/6] Mã hóa {len(thumb_paths)} khung hình bằng {SIGLIP2_SO400M_MODEL_ID} -> {so400m_out_dir}...",
            flush=True,
        )
        so_vec_cache = work_cache / "so400m384_vectors.f32.npy"
        so_vecs = None
        if so_vec_cache.is_file():
            arr = np.load(so_vec_cache).astype(np.float32)
            if arr.shape == (len(thumb_paths), 1152):
                so_vecs = arr
        if so_vecs is None:
            siglip_hi = Siglip2Encoder(model_id=SIGLIP2_SO400M_MODEL_ID)
            so_vecs = siglip_hi.encode_images(thumb_paths, batch_size=8)
            np.save(so_vec_cache, so_vecs)
            del siglip_hi
            _clear_cuda()

        built_so = build_index_atomic(
            so400m_out_dir,
            version=so400m_out_dir.name,
            split="ext",
            encoder_id=SIGLIP2_SO400M_MODEL_ID,
            videos=videos,
            frames=frames,
            frame_vectors=so_vecs,
            evidences=all_evidences,
            shots=shots,
            text_encoder_id=MULTILINGUAL_TEXT_MODEL_ID,
            asr_text_vectors=asr_vecs,
        )
        st_so = IndexStore.open(built_so, verify_hashes=True)
        print(f"[OK] Đã dựng và kiểm tra {so400m_out_dir.name}: {st_so.manifest['counts']}", flush=True)
        st_so.close()

    print(f"[DONE] Hoàn tất xây dựng chỉ mục heldout-30 sau {time.perf_counter() - t_all:.1f}s", flush=True)
    return built_base, built_so


def main() -> None:
    parser = argparse.ArgumentParser(description="Dựng chỉ mục kiểm định độc lập heldout-30 (HO01-HO30)")
    parser.add_argument("--manifest", default="data/heldout_30.csv")
    parser.add_argument("--out", default="index/heldout-30")
    parser.add_argument("--so400m-out", default="runs/heldout-30-so400m")
    parser.add_argument("--skip-so400m", action="store_true")
    parser.add_argument("--ocr-stride", type=int, default=2)
    args = parser.parse_args()
    build_heldout30_indexes(
        ROOT,
        manifest_csv=ROOT / args.manifest,
        out_dir=ROOT / args.out,
        so400m_out_dir=None if args.skip_so400m else (ROOT / args.so400m_out),
        ocr_stride=args.ocr_stride,
    )


if __name__ == "__main__":
    main()
