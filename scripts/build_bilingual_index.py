"""Xây dựng chỉ mục song ngữ Việt–Anh `index/bilingual-vi-en` (30 video: 24 Việt + 6 Anh).

Tái sử dụng vector khung hình, cảnh, ASR và OCR đã tính sẵn của 24 video tiếng Việt từ `index/ext-vn-24`,
chỉ chạy mới PySceneDetect, Silero-VAD + faster-whisper (tự nhận diện ngôn ngữ), PP-OCRv5 + VietOCR
và SigLIP 2 cho 6 video tiếng Anh `EN01–EN06`, sau đó nhúng toàn bộ câu thoại VI + EN vào cùng không gian
xuyên ngôn ngữ bằng `intfloat/multilingual-e5-base` (MIT).
"""

from __future__ import annotations

import argparse
from contextlib import closing
import csv
import gc
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.drive_media import get_external_media_cache_dir
from sir.encoders import (
    SIGLIP2_MODEL_ID,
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
ENGLISH_WHISPER_CT2_ID = "Systran/faster-whisper-small"


def build_bilingual_index(
    project_root: Path,
    *,
    base_vn_index: Path,
    manifest_csv: Path,
    out_dir: Path,
    asr_model: str = ENGLISH_WHISPER_CT2_ID,
    text_model: str = MULTILINGUAL_TEXT_MODEL_ID,
    ocr_stride: int = 2,
) -> Path:
    import torch

    cache_dir = get_external_media_cache_dir()
    thumbs_dir = cache_dir / "thumbs"
    wavs_dir = cache_dir / ".cache_bilingual" / "wav16k"
    work_cache = cache_dir / ".cache_bilingual"
    work_cache.mkdir(parents=True, exist_ok=True)

    # 1. Nạp dữ liệu sẵn có của 24 video tiếng Việt từ index/ext-vn-24
    print(f"[1/5] Loading 24 Vietnamese videos from {base_vn_index}...", flush=True)
    base_store = IndexStore.open(base_vn_index, verify_hashes=True)
    try:
        vn_videos = [base_store.videos[v] for v in sorted(base_store.videos.keys())]
        vn_shots = [
            ShotRecord(vid=v, start_ms=s, end_ms=e)
            for v in sorted(base_store.shots_by_vid.keys())
            for (s, e) in base_store.shots_by_vid[v]
        ]
        vn_frames: list[FrameRecord] = []
        for fid in range(len(base_store.frame_lookup)):
            v, pts, thumb_rel = base_store.frame_lookup[fid]
            vn_frames.append(FrameRecord(vid=v, pts_ms=pts, thumb_rel=thumb_rel))
        vn_vecs = np.array(base_store.vectors, dtype=np.float32, copy=True)

        vn_evidences: list[RawEvidenceRecord] = []
        with closing(base_store.connect_ro()) as conn:
            for r in conn.execute(
                "SELECT vid, kind, start_ms, end_ms, raw_text, bbox_json, conf FROM evidence ORDER BY id ASC"
            ):
                vn_evidences.append(
                    RawEvidenceRecord(
                        vid=str(r["vid"]),
                        kind=str(r["kind"]),
                        start_ms=int(r["start_ms"]),
                        end_ms=int(r["end_ms"]),
                        raw_text=str(r["raw_text"]),
                        conf=float(r["conf"]),
                        bbox=json.loads(r["bbox_json"]) if r["bbox_json"] else None,
                        lang="vi",
                    )
                )
    finally:
        base_store.close()

    # 2. Đọc các video tiếng Anh mới (EN01..EN06) từ manifest_csv
    vn_vids = {v.vid for v in vn_videos}
    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        all_csv_rows = list(csv.DictReader(f))
    en_rows = [r for r in all_csv_rows if r["vid"].strip() not in vn_vids]
    if not en_rows:
        raise RuntimeError(f"Không có video tiếng Anh mới trong {manifest_csv}")

    print(f"[2/5] Probing shots, frames and WAV for {len(en_rows)} English videos...", flush=True)
    en_videos: list[VideoRecord] = []
    en_shots: list[ShotRecord] = []
    en_frames: list[FrameRecord] = []
    en_thumb_paths: list[Path] = []
    en_audio_meta: dict[str, tuple[int, Path]] = {}

    for row in en_rows:
        vid = row["vid"].strip()
        rel_path = row["rel_path"].strip()
        play_mp4 = cache_dir / rel_path
        if not play_mp4.is_file():
            raise FileNotFoundError(f"Thiếu {play_mp4}. Hãy chạy scripts/build_bilingual_corpus.py trước.")
        info = probe_media_info(play_mp4)
        sha = sha256_file(play_mp4)
        en_videos.append(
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
        en_shots.extend(detect_shots_pyscenedetect(play_mp4, vid, info.duration_ms))
        extracted = extract_frames_1fps_with_pts(play_mp4, vid, thumbs_dir, fps=1.0)
        for jpg_path, pts_ms, rel_name in extracted:
            en_frames.append(FrameRecord(vid=vid, pts_ms=pts_ms, thumb_rel=rel_name))
            en_thumb_paths.append(jpg_path)

        wav_file = wavs_dir / f"{vid}_{sha[:10]}.wav"
        if not wav_file.is_file():
            extract_wav_16k_mono(play_mp4, wav_file)
        en_audio_meta[vid] = (info.audio_stream_start_ms, wav_file)

    # 3. Chạy Silero-VAD + faster-whisper-small (--asr-lang auto) cho 6 video tiếng Anh
    print(f"[3/5] Running Whisper ASR ({asr_model}, language=auto) on {len(en_videos)} English videos...", flush=True)
    asr_cache = work_cache / "asr_en.jsonl"
    cached_en_asr = load_evidence_jsonl(asr_cache, expected_kind="ASR") if asr_cache.is_file() else []
    done_asr_vids = {r.vid for r in cached_en_asr}
    need_asr = [v for v in en_videos if v.vid not in done_asr_vids]
    if need_asr:
        transcriber = SileroPhoWhisperTranscriber(model_id=asr_model)
        with asr_cache.open("a", encoding="utf-8") as f_asr:
            for v in need_asr:
                aud_offset, wav_file = en_audio_meta[v.vid]
                recs = transcriber.transcribe_wav(wav_file, v.vid, aud_offset, language="auto")
                print(f"  -> {v.vid}: {len(recs)} ASR segments (langs={sorted({r.lang for r in recs})})", flush=True)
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
                                "lang": nr.lang or "en",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                f_asr.flush()
                cached_en_asr.extend(recs)
        del transcriber
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 4. Chạy PP-OCRv5 (.venv-ocr) + VietOCR (đọc cả chữ Latin tiếng Anh) cho 6 video tiếng Anh
    print(f"[4/5] Running OCR on {len(en_videos)} English videos...", flush=True)
    ocr_cache = work_cache / "ocr_en.jsonl"
    cached_en_ocr = load_evidence_jsonl(ocr_cache, expected_kind="OCR") if ocr_cache.is_file() else []
    done_ocr_vids = {r.vid for r in cached_en_ocr}
    missing_ocr_vids = sorted({v.vid for v in en_videos} - done_ocr_vids)
    if missing_ocr_vids:
        ocr_py = project_root / ".venv-ocr" / "Scripts" / "python.exe"
        ocr_script = project_root / "scripts" / "ocr_worker.py"
        det_out = work_cache / "ocr_det_en.jsonl"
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
                            "lang": "en",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        cached_en_ocr.extend(refined)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 5. Mã hóa khung hình tiếng Anh bằng SigLIP 2 và nhúng toàn bộ ASR VI+EN bằng multilingual-e5-base
    print(f"[5/5] Encoding {len(en_thumb_paths)} EN frames (SigLIP 2) and all VI+EN ASR ({text_model})...", flush=True)
    siglip = Siglip2Encoder(model_id=SIGLIP2_MODEL_ID)
    en_vecs = siglip.encode_images(en_thumb_paths)
    del siglip
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    all_videos = vn_videos + en_videos
    all_shots = vn_shots + en_shots
    all_frames = vn_frames + en_frames
    all_frame_vecs = np.vstack([vn_vecs, en_vecs]).astype(np.float32)
    all_evidences = vn_evidences + [
        RawEvidenceRecord(
            vid=r.vid, kind=r.kind, start_ms=r.start_ms, end_ms=r.end_ms,
            raw_text=r.raw_text, conf=r.conf, bbox=r.bbox, lang=r.lang or "en",
        )
        for r in (cached_en_asr + cached_en_ocr)
    ]

    asr_only = indexable_asr_records(all_evidences)
    t_enc = VietnameseTextEncoder(model_id=text_model)
    asr_vecs = t_enc.encode_texts([e.raw_text for e in asr_only], is_query=False)
    del t_enc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    built = build_index_atomic(
        out_dir,
        version=out_dir.name,
        split="ext",
        encoder_id=SIGLIP2_MODEL_ID,
        videos=all_videos,
        frames=all_frames,
        frame_vectors=all_frame_vecs,
        evidences=all_evidences,
        shots=all_shots,
        text_encoder_id=text_model,
        asr_text_vectors=asr_vecs,
    )
    verified = IndexStore.open(built, verify_hashes=True)
    print(f"[OK] Built and verified bilingual index '{verified.version}': {verified.manifest['counts']}")
    verified.close()
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description="Dựng chỉ mục song ngữ 30 video (24 VI + 6 EN)")
    parser.add_argument("--base-vn-index", default="index/ext-vn-24")
    parser.add_argument("--manifest", default="data/bilingual_vi_en.csv")
    parser.add_argument("--out", default="index/bilingual-vi-en")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    build_bilingual_index(
        root,
        base_vn_index=root / args.base_vn_index,
        manifest_csv=root / args.manifest,
        out_dir=root / args.out,
    )


if __name__ == "__main__":
    main()
