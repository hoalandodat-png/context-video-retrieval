"""Luồng nạp và lập chỉ mục ngoại tuyến theo lô (`python -m sir.ingest`).

- Chặn đọc tệp nằm trong thư mục `labels/` (`PermissionError`).
- Mã hóa MP4 phát lại CFR với `-c:v libx264 -g 30 -sc_threshold 0 -movflags +faststart`.
- Xử lý video không có luồng âm thanh, video quay dọc, VFR hoặc ngắn < 8s.
- Đọc `pts_time` qua bộ lọc `showinfo` của FFmpeg và cộng bù `audio_stream_start_ms` từ `ffprobe`.
- Lưu đệm kết quả trung gian theo `SHA-256`; chạy tuần tự từng mô hình trong giới hạn 8 GB VRAM.
- Ghi nguyên tử `.tmp -> replace` qua `build_index_atomic`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np

from sir.encoders import (
    DEFAULT_TEXT_EMBED_ID,
    PHOWHISPER_CT2_MODEL_ID,
    SIGLIP2_MODEL_ID,
    DeterministicBagEncoder,
    Siglip2Encoder,
    SileroPhoWhisperTranscriber,
    VietnameseTextEncoder,
    detect_shots_pyscenedetect,
    refine_ocr_records_with_vietocr,
)
from sir.storage import (
    FrameRecord,
    IndexIntegrityError,
    RawEvidenceRecord,
    ShotRecord,
    VideoRecord,
    build_index_atomic,
    indexable_asr_records,
    sha256_file,
)


_SHOWINFO_PTS_RE = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


@dataclass(frozen=True)
class ProbedMediaInfo:
    duration_ms: int
    has_audio: bool
    audio_stream_start_ms: int
    width: int
    height: int


def resolve_ffmpeg_binary(tool_name: str = "ffmpeg") -> str:
    """Tìm nhị phân `ffmpeg` hoặc `ffprobe` trên PATH, `SIR_FFMPEG_DIR` hoặc thư mục WinGet Packages."""
    env_dir = os.environ.get("SIR_FFMPEG_DIR", "").strip()
    if env_dir:
        cand = Path(env_dir) / f"{tool_name}.exe"
        if cand.is_file():
            return str(cand)

    found = shutil.which(tool_name)
    if found:
        return found

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        winget_root = Path(local_app) / "Microsoft" / "WinGet" / "Packages"
        if winget_root.is_dir():
            matches = list(winget_root.rglob(f"{tool_name}.exe"))
            if matches:
                return str(matches[0])

    return tool_name


def assert_not_in_labels_dir(path: Path, project_root: Path | None = None) -> None:
    """Chặn `sir.ingest` đọc tệp nằm trong thư mục `labels/`."""
    resolved = path.resolve()
    parts_lower = {p.lower() for p in resolved.parts}
    if "labels" in parts_lower:
        raise PermissionError(
            f"sir.ingest không được đọc tệp trong thư mục 'labels/': {resolved}"
        )
    if project_root is not None:
        labels_dir = (project_root.resolve() / "labels").resolve()
        if resolved == labels_dir or labels_dir in resolved.parents:
            raise PermissionError(
                f"sir.ingest không được truy cập thư mục 'labels/': {resolved}"
            )


def build_ffmpeg_playback_cmd(
    input_mp4: Path, output_mp4: Path, *, has_audio: bool = True, ffmpeg_bin: str | None = None
) -> list[str]:
    """Lệnh FFmpeg chuẩn hóa video phát lại CFR tua chính xác `<= 0,5 giây` qua HTTP 206."""
    exe = ffmpeg_bin or resolve_ffmpeg_binary("ffmpeg")
    cmd = [
        exe,
        "-y",
        "-i",
        str(input_mp4),
        "-r",
        "30",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-g",
        "30",
        "-sc_threshold",
        "0",
        "-movflags",
        "+faststart",
    ]
    if has_audio:
        cmd.extend(["-c:a", "aac", "-ac", "1", "-b:a", "128k"])
    else:
        cmd.append("-an")
    cmd.append(str(output_mp4))
    return cmd


def parse_showinfo_pts_ms(ffmpeg_stderr: str) -> list[int]:
    """Trích danh sách mốc trình chiếu thật `pts_ms` từ log bộ lọc `showinfo` của FFmpeg."""
    return [int(round(float(m.group(1)) * 1000.0)) for m in _SHOWINFO_PTS_RE.finditer(ffmpeg_stderr)]


def probe_media_info(mp4_path: Path) -> ProbedMediaInfo:
    """Đọc thời lượng, kích thước ngang/dọc và trạng thái luồng âm thanh bằng `ffprobe`."""
    ffprobe_exe = resolve_ffmpeg_binary("ffprobe")
    cmd = [
        ffprobe_exe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(mp4_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        raise IndexIntegrityError(
            f"Tệp media hỏng header hoặc không đọc được qua ffprobe ({mp4_path}): {res.stderr.strip()}"
        )
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    video_streams = [s for s in streams if s.get("codec_type") == "video"]
    if not video_streams:
        raise IndexIntegrityError(f"Tệp {mp4_path} không chứa luồng hình ảnh hợp lệ")

    dur_s = float(info.get("format", {}).get("duration") or video_streams[0].get("duration") or 0.0)
    duration_ms = max(1, int(round(dur_s * 1000.0)))
    width = int(video_streams[0].get("width", 0) or 0)
    height = int(video_streams[0].get("height", 0) or 0)

    has_audio = False
    audio_start_ms = 0
    for st in streams:
        if st.get("codec_type") == "audio":
            has_audio = True
            st_start = float(st.get("start_time", 0.0) or 0.0)
            audio_start_ms = max(0, int(round(st_start * 1000.0)))
            break

    return ProbedMediaInfo(
        duration_ms=duration_ms,
        has_audio=has_audio,
        audio_stream_start_ms=audio_start_ms,
        width=width,
        height=height,
    )


def probe_media_timing(mp4_path: Path) -> tuple[int, int]:
    """Tương thích hàm gọn trả `(duration_ms, audio_stream_start_ms)`."""
    p = probe_media_info(mp4_path)
    return p.duration_ms, p.audio_stream_start_ms


def extract_frames_1fps_with_pts(
    playback_mp4: Path, vid: str, thumbs_dir: Path, *, fps: float = 1.0
) -> list[tuple[Path, int, str]]:
    """Trích ảnh JPEG theo mật độ `fps` (mặc định `1.0` ảnh/giây) kèm `showinfo pts_time`."""
    if fps <= 0:
        raise ValueError(f"fps phải > 0, nhận {fps}")
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    # A cancelled FFmpeg process must not remove an earlier, usable set of thumbnails.
    with tempfile.TemporaryDirectory(dir=thumbs_dir) as staging:
        return _extract_frames(playback_mp4, vid, thumbs_dir, fps, Path(staging))


def _extract_frames(
    playback_mp4: Path, vid: str, thumbs_dir: Path, fps: float, staging: Path
) -> list[tuple[Path, int, str]]:
    ffmpeg_exe = resolve_ffmpeg_binary("ffmpeg")
    pattern = staging / "frame_%05d.jpg"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(playback_mp4),
        "-vf",
        f"fps={fps},showinfo",
        "-q:v",
        "3",
        "-start_number",
        "0",
        str(pattern),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Trích khung hình FFmpeg thất bại cho {vid}: {res.stderr[-500:]}")

    jpgs = sorted(staging.glob("frame_*.jpg"))
    if not jpgs:
        raise RuntimeError(f"FFmpeg không trích được ảnh cho {vid}")
    pts_list = parse_showinfo_pts_ms(res.stderr)
    step_ms = int(round(1000.0 / fps))
    out: list[tuple[Path, int, str]] = []
    for idx, jpg in enumerate(jpgs):
        pts_ms = pts_list[idx] if idx < len(pts_list) else idx * step_ms
        if abs(fps - 1.0) < 1e-6:
            target_name = f"{vid}_{pts_ms // 1000:04d}.jpg"
        else:
            target_name = f"{vid}_{pts_ms:07d}ms.jpg"
        target_path = thumbs_dir / target_name
        jpg.replace(target_path)
        out.append((target_path, pts_ms, target_name))
    names = {name for _, _, name in out}
    for old in thumbs_dir.glob(f"{vid}_*.jpg"):
        if old.name not in names and re.fullmatch(r"(?:raw_)?\d+(?:ms)?", old.stem[len(vid) + 1:]):
            old.unlink()
    return out


def extract_wav_16k_mono(playback_mp4: Path, out_wav: Path) -> Path:
    """Trích luồng âm thanh WAV PCM 16-bit mono 16 kHz cho Silero-VAD + PhoWhisper."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = resolve_ffmpeg_binary("ffmpeg")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(playback_mp4),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Trích WAV 16kHz thất bại cho {playback_mp4}: {res.stderr[-400:]}")
    return out_wav


def load_source_manifest_csv(manifest_csv: Path, data_root: Path) -> list[VideoRecord]:
    """Đọc danh mục nguồn `data/dev.csv` hoặc `data/test.csv` và kiểm tra mã băm / quyền dùng."""
    assert_not_in_labels_dir(manifest_csv)
    records: list[VideoRecord] = []
    seen_vids: set[str] = set()

    with manifest_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vid = row["vid"].strip()
            if vid in seen_vids:
                raise IndexIntegrityError(f"Trùng mã video {vid} trong {manifest_csv}")
            seen_vids.add(vid)

            rel_path = row["rel_path"].strip()
            abs_video = (data_root / rel_path).resolve()
            assert_not_in_labels_dir(abs_video)

            duration_ms = int(row["duration_ms"])
            if duration_ms <= 0:
                raise IndexIntegrityError(f"Video {vid} có duration_ms không hợp lệ: {duration_ms}")

            sha = row.get("sha256", "").strip()
            if abs_video.is_file():
                actual_sha = sha256_file(abs_video)
                if sha and sha != actual_sha:
                    raise IndexIntegrityError(
                        f"Mã SHA-256 của {vid} không khớp danh mục ({actual_sha} != {sha})"
                    )
                sha = actual_sha
            elif not sha:
                sha = "pending-local-file"

            records.append(
                VideoRecord(
                    vid=vid,
                    rel_path=rel_path,
                    duration_ms=duration_ms,
                    source_group=row["source_group"].strip(),
                    split=row["split"].strip().lower(),
                    rights=row["rights"].strip(),
                    sha256=sha,
                )
            )
    return records


def load_evidence_jsonl(jsonl_path: Path, expected_kind: str | None = None) -> list[RawEvidenceRecord]:
    """Nạp tệp `asr.jsonl` hoặc `ocr.jsonl` (tạo từ tiến trình `.venv-ocr` độc lập)."""
    assert_not_in_labels_dir(jsonl_path)
    out: list[RawEvidenceRecord] = []
    if not jsonl_path.is_file():
        return out
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        kind = str(obj["kind"]).upper()
        if expected_kind and kind != expected_kind:
            continue
        out.append(
            RawEvidenceRecord(
                vid=str(obj["vid"]),
                kind=kind,
                start_ms=int(obj["start_ms"]),
                end_ms=int(obj["end_ms"]),
                raw_text=str(obj["text"]),
                conf=float(obj.get("conf", 1.0)),
                bbox=obj.get("bbox"),
                lang=str(obj.get("lang", "")),
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Lập chỉ mục ngoại tuyến theo lô (sir.ingest)")
    parser.add_argument("--manifest", required=True, help="Danh mục nguồn CSV (vd: data/dev.csv)")
    parser.add_argument("--out", required=True, help="Thư mục phiên bản chỉ mục xuất ra (vd: index/dev-v1)")
    parser.add_argument("--data-root", default="data", help="Thư mục gốc chứa video phát lại & thumbs")
    parser.add_argument("--raw-dir", default="", help="Thư mục video thô (nếu cần tự chuẩn hóa MP4 CFR)")
    parser.add_argument("--asr-jsonl", default="", help="Tệp JSONL kết quả ASR (nếu đã tách sẵn)")
    parser.add_argument("--ocr-jsonl", default="", help="Tệp JSONL kết quả OCR từ .venv-ocr")
    parser.add_argument("--auto-asr", action="store_true", help="Tự trích WAV 16kHz và chạy Silero-VAD + PhoWhisper")
    parser.add_argument("--auto-ocr", action="store_true", help="Tự gọi .venv-ocr chạy PP-OCRv5 trên khung hình")
    parser.add_argument("--ocr-stride", type=int, default=2, help="Bước khung quét OCR (mặc định 2 = mỗi 2s cho thẻ 3-6s)")
    parser.add_argument("--fps", type=float, default=1.0, help="Mật độ lấy mẫu ảnh/giây (mặc định 1.0)")
    parser.add_argument("--encoder", default=SIGLIP2_MODEL_ID, help="Checkpoint mã hóa ảnh")
    parser.add_argument("--asr-model", default=PHOWHISPER_CT2_MODEL_ID, help="Checkpoint nhận dạng lời nói (PhoWhisper CT2 hoặc Whisper đa ngôn ngữ)")
    parser.add_argument("--asr-lang", default="vi", help="Ngôn ngữ ASR ('vi', 'en' hoặc 'auto' nhận diện theo từng đoạn VAD)")
    parser.add_argument("--hybrid-text-encoder", default="", help="Checkpoint nhúng câu (Việt hoặc đa ngôn ngữ như BAAI/bge-m3, intfloat/multilingual-e5-base)")
    parser.add_argument("--mock", action="store_true", help="Chạy chế độ giả lập tất định trên CPU để kiểm luồng")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    out_dir = Path(args.out)
    data_root = Path(args.data_root)
    assert_not_in_labels_dir(manifest_path)
    assert_not_in_labels_dir(data_root)

    raw_videos = load_source_manifest_csv(manifest_path, data_root)
    if not raw_videos:
        raise SystemExit("Danh mục nguồn rỗng.")
    splits = {v.split for v in raw_videos}
    split_name = next(iter(splits)) if len(splits) == 1 else "mixed"

    thumbs_dir = data_root / "thumbs"
    wavs_dir = data_root / ".cache" / "wav16k"
    updated_videos: list[VideoRecord] = []
    frames: list[FrameRecord] = []
    shots: list[ShotRecord] = []
    thumb_paths: list[Path] = []
    audio_meta: dict[str, tuple[bool, int, Path]] = {}

    for v in raw_videos:
        print(f"[{len(updated_videos) + 1}/{len(raw_videos)}] {v.vid}", flush=True)
        playback_file = data_root / v.rel_path
        if args.raw_dir and not playback_file.is_file():
            raw_cand = Path(args.raw_dir) / Path(v.rel_path).name
            if raw_cand.is_file():
                raw_info = probe_media_info(raw_cand)
                playback_file.parent.mkdir(parents=True, exist_ok=True)
                cmd = build_ffmpeg_playback_cmd(raw_cand, playback_file, has_audio=raw_info.has_audio)
                subprocess.run(cmd, check=True, capture_output=True)

        if playback_file.is_file() and not args.mock:
            info = probe_media_info(playback_file)
            actual_sha = sha256_file(playback_file)
            v = VideoRecord(
                vid=v.vid,
                rel_path=v.rel_path,
                duration_ms=info.duration_ms,
                source_group=v.source_group,
                split=v.split,
                rights=v.rights,
                sha256=actual_sha,
            )
            shots.extend(detect_shots_pyscenedetect(playback_file, v.vid, v.duration_ms))

            extracted = extract_frames_1fps_with_pts(playback_file, v.vid, thumbs_dir, fps=args.fps)
            for jpg_path, pts_ms, rel_name in extracted:
                frames.append(FrameRecord(vid=v.vid, pts_ms=pts_ms, thumb_rel=rel_name))
                thumb_paths.append(jpg_path)

            wav_file = wavs_dir / f"{v.vid}_{actual_sha[:10]}.wav"
            if info.has_audio and args.auto_asr:
                if not wav_file.is_file():
                    extract_wav_16k_mono(playback_file, wav_file)
            audio_meta[v.vid] = (info.has_audio, info.audio_stream_start_ms, wav_file)
        else:
            shots.append(ShotRecord(vid=v.vid, start_ms=0, end_ms=v.duration_ms))
            step_ms = max(100, int(round(1000.0 / args.fps)))
            n_frames = max(1, v.duration_ms // step_ms)
            for idx_f in range(n_frames):
                pts_ms = idx_f * step_ms
                rel_thumb = (
                    f"{v.vid}_{pts_ms // 1000:04d}.jpg"
                    if abs(args.fps - 1.0) < 1e-6
                    else f"{v.vid}_{pts_ms:07d}ms.jpg"
                )
                frames.append(FrameRecord(vid=v.vid, pts_ms=pts_ms, thumb_rel=rel_thumb))
                thumb_paths.append(thumbs_dir / rel_thumb)
        updated_videos.append(v)

    evidences: list[RawEvidenceRecord] = []
    cache_dir = data_root / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.asr_jsonl:
        evidences.extend(load_evidence_jsonl(Path(args.asr_jsonl), expected_kind="ASR"))
    elif args.auto_asr and not args.mock:
        asr_cache = cache_dir / f"asr_{out_dir.name}.jsonl"
        if asr_cache.is_file():
            cached_asr = load_evidence_jsonl(asr_cache, expected_kind="ASR")
            done_vids = {r.vid for r in cached_asr}
        else:
            cached_asr = []
            done_vids = set()

        need_vids = [
            v for v in updated_videos
            if v.vid not in done_vids and audio_meta.get(v.vid, (False, 0, Path()))[0]
        ]
        if need_vids:
            transcriber = SileroPhoWhisperTranscriber(model_id=args.asr_model)
            with asr_cache.open("a", encoding="utf-8") as f_asr:
                for v in need_vids:
                    has_aud, aud_offset, wav_file = audio_meta[v.vid]
                    if has_aud and wav_file.is_file():
                        new_recs = transcriber.transcribe_wav(
                            wav_file, v.vid, aud_offset, language=args.asr_lang
                        )
                        for nr in new_recs:
                            f_asr.write(
                                json.dumps(
                                    {
                                        "vid": nr.vid,
                                        "kind": "ASR",
                                        "start_ms": nr.start_ms,
                                        "end_ms": nr.end_ms,
                                        "text": nr.raw_text,
                                        "conf": nr.conf,
                                        "lang": nr.lang,
                                    },
                                    ensure_ascii=False,
                                )
                                + "\n"
                            )
                        f_asr.flush()
                        cached_asr.extend(new_recs)
            del transcriber  # Giải phóng VRAM trước khi nạp mô hình tiếp theo
        valid_vids = {v.vid for v in updated_videos}
        evidences.extend([r for r in cached_asr if r.vid in valid_vids])

    if args.ocr_jsonl:
        evidences.extend(load_evidence_jsonl(Path(args.ocr_jsonl), expected_kind="OCR"))
    elif args.auto_ocr and not args.mock:
        refined_ocr_cache = cache_dir / f"ocr_vietocr_{out_dir.name}.jsonl"
        valid_vids = {v.vid for v in updated_videos}
        cached_ocr = (
            [r for r in load_evidence_jsonl(refined_ocr_cache, expected_kind="OCR") if r.vid in valid_vids]
            if refined_ocr_cache.is_file()
            else []
        )
        done_ocr_vids = {r.vid for r in cached_ocr}
        missing_ocr_vids = sorted(valid_vids - done_ocr_vids)

        if missing_ocr_vids:
            project_root = Path(__file__).resolve().parent.parent
            ocr_py = project_root / ".venv-ocr" / "Scripts" / "python.exe"
            ocr_script = project_root / "scripts" / "ocr_worker.py"
            det_ocr_out = cache_dir / f"ocr_det_{out_dir.name}.jsonl"
            if not ocr_py.is_file():
                raise FileNotFoundError(f"Chưa khởi tạo môi trường OCR tách biệt tại {ocr_py}")
            subprocess.run(
                [
                    str(ocr_py),
                    str(ocr_script),
                    "--frames-dir",
                    str(thumbs_dir),
                    "--out",
                    str(det_ocr_out),
                    "--stride",
                    str(args.ocr_stride),
                    "--only-vids",
                    ",".join(missing_ocr_vids),
                ],
                check=True,
            )
            all_ocr = load_evidence_jsonl(det_ocr_out, expected_kind="OCR")
            new_det_ocr = [r for r in all_ocr if r.vid in set(missing_ocr_vids)]
            new_refined_ocr = refine_ocr_records_with_vietocr(new_det_ocr, thumbs_dir)
            with refined_ocr_cache.open("a", encoding="utf-8") as f_ocr:
                for nr in new_refined_ocr:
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
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            cached_ocr.extend(new_refined_ocr)
        evidences.extend(cached_ocr)

    asr_only = indexable_asr_records(evidences)
    print(f"[Index] {len(frames)} frames, {len(asr_only)} ASR", flush=True)
    if args.mock:
        mock_enc = DeterministicBagEncoder(dim=64)
        encoder_id = mock_enc.encoder_id
        frame_vecs = mock_enc.encode_texts([f"{fr.vid} {fr.pts_ms}" for fr in frames])
        text_enc_id = mock_enc.model_id if asr_only else ""
        asr_vecs = mock_enc.encode_texts([e.raw_text for e in asr_only]) if asr_only else None
    else:
        siglip = Siglip2Encoder(model_id=args.encoder)
        encoder_id = siglip.encoder_id
        missing = [p for p in thumb_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Thiếu {len(missing)} ảnh khung hình (ví dụ: {missing[0]}). Hãy kiểm tra FFmpeg."
            )
        frame_vecs = siglip.encode_images(thumb_paths)
        del siglip  # Giải phóng VRAM trước khi nạp mô hình nhúng câu tiếng Việt

        asr_vecs = None
        text_enc_id = ""
        if args.hybrid_text_encoder and asr_only:
            t_enc = VietnameseTextEncoder(
                model_id=args.hybrid_text_encoder or DEFAULT_TEXT_EMBED_ID
            )
            text_enc_id = t_enc.model_id
            asr_vecs = t_enc.encode_texts([e.raw_text for e in asr_only])
            del t_enc

    built = build_index_atomic(
        out_dir,
        version=out_dir.name,
        split=split_name,
        encoder_id=encoder_id,
        videos=updated_videos,
        frames=frames,
        frame_vectors=np.asarray(frame_vecs, dtype=np.float32),
        evidences=evidences,
        shots=shots,
        text_encoder_id=text_enc_id or None,
        asr_text_vectors=asr_vecs,
    )
    print(f"[OK] Đã ghi nguyên tử chỉ mục phiên bản '{out_dir.name}' tại: {built}")


if __name__ == "__main__":
    main()
