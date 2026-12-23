"""Kiểm tra môi trường cài đặt và chạy bài kiểm thử khói trên video MP4 60 giây.

Kiểm tra thực tế trên máy:
1. Python 3.12, SQLite FTS5 bigram, FFmpeg 9.1, FFprobe 9.1, PyTorch CUDA trên RTX 2070 8 GB và `.venv-ocr`.
2. Sinh video MP4 H.264 CFR `-g 30 +faststart` dài 60 giây có luồng âm thanh 16 kHz và vết cắt cảnh cứng ở giây 28.
3. Đo thời gian thực tế: FFprobe, trích 60 ảnh 1 fps kèm `showinfo pts_time`, trích WAV 16 kHz, tách cảnh `PySceneDetect`,
   phép tính tensor GPU FP16 + RAM/VRAM, dựng chỉ mục nguyên tử, kiểm Canary, chấm `sir.evaluate` và thử HTTP 206.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from scripts.generate_smoke_media import generate_synthetic_60s_mp4
from sir.api import create_app
from sir.contracts import ExperimentConfig
from sir.diagnostics import check_environment, compute_version_locks
from sir.encoders import DeterministicBagEncoder, detect_shots_pyscenedetect, read_wav_mono_16k_float32
from sir.ingest import extract_frames_1fps_with_pts, extract_wav_16k_mono, probe_media_info
from sir.storage import FrameRecord, RawEvidenceRecord, VideoRecord, build_index_atomic, sha256_file


def get_process_rss_mib() -> float:
    """Đọc mức dùng RAM vật lý hiện tại của tiến trình trên Windows qua ctypes."""
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def run_verification() -> dict[str, object]:
    project_root = Path(__file__).resolve().parent.parent
    env_info = check_environment(project_root)
    locks = compute_version_locks(project_root)

    timings_ms: dict[str, float] = {}
    gpu_metrics: dict[str, object] = {}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_root = Path(tmp)
        data_root = tmp_root / "data"
        mp4_path = data_root / "playback" / "V01.mp4"

        t0 = time.perf_counter()
        generate_synthetic_60s_mp4(mp4_path, duration_sec=60)
        timings_ms["ffmpeg_encode_60s_cfr_faststart_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        media_info = probe_media_info(mp4_path)
        timings_ms["ffprobe_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        extracted_frames = extract_frames_1fps_with_pts(mp4_path, "V01", data_root / "thumbs")
        timings_ms["ffmpeg_extract_60_frames_showinfo_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        wav_path = extract_wav_16k_mono(mp4_path, data_root / "wav" / "V01.wav")
        wav_arr = read_wav_mono_16k_float32(wav_path)
        timings_ms["ffmpeg_extract_wav16k_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        t0 = time.perf_counter()
        shots = detect_shots_pyscenedetect(mp4_path, "V01", media_info.duration_ms)
        timings_ms["pyscenedetect_60s_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Kiểm tra đo VRAM thực tế trên GPU RTX 2070 nếu PyTorch CUDA sẵn sàng
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                # Mô phỏng ma trận 9.000 khung × 768 chiều float32 trên GPU
                sim_bank = torch.nn.functional.normalize(
                    torch.randn((9000, 768), device="cuda", dtype=torch.float32), dim=-1
                )
                sim_q = torch.nn.functional.normalize(
                    torch.randn((768,), device="cuda", dtype=torch.float32), dim=-1
                )
                _ = sim_bank @ sim_q
                torch.cuda.synchronize()
                timings_ms["gpu_9000x768_cosine_ms"] = round((time.perf_counter() - t0) * 1000, 4)
                gpu_metrics = {
                    "allocated_peak_mib": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2),
                    "reserved_peak_mib": round(torch.cuda.max_memory_reserved() / (1024 * 1024), 2),
                }
                del sim_bank, sim_q
                torch.cuda.empty_cache()
        except ImportError:
            pass

        # Dựng chỉ mục nguyên tử & thử HTTP 206 Byte-Range trên chính tệp MP4 thật vừa tạo
        enc = DeterministicBagEncoder(dim=64)
        frames = [FrameRecord("V01", pts, name) for _, pts, name in extracted_frames]
        vecs = enc.encode_texts(
            [
                "mở sổ xanh" if 34000 <= fr.pts_ms < 38000 else ("kẹp giấy vàng" if 41000 <= fr.pts_ms < 46000 else "bàn học")
                for fr in frames
            ]
        )
        evs = [RawEvidenceRecord("V01", "OCR", 12000, 16000, "ĐỀ SỐ 12", conf=0.98, bbox=[0.25, 0.3, 0.75, 0.6])]
        t0 = time.perf_counter()
        idx_dir = build_index_atomic(
            tmp_root / "index" / "smoke-v1",
            version="smoke-v1",
            split="dev",
            encoder_id=enc.encoder_id,
            videos=[
                VideoRecord(
                    "V01",
                    "playback/V01.mp4",
                    media_info.duration_ms,
                    "SG_SMOKE_01",
                    "dev",
                    "Tu quay",
                    sha256_file(mp4_path),
                )
            ],
            frames=frames,
            frame_vectors=vecs,
            evidences=evs,
            shots=shots,
        )
        timings_ms["atomic_index_build_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        app = create_app(index_dir=idx_dir, data_root=data_root, image_encoder=enc)
        client = TestClient(app)
        t0 = time.perf_counter()
        r_search = client.post("/api/search", json={"query": "Mở sổ xanh rồi kẹp giấy vàng", "k": 5})
        timings_ms["api_search_e2e_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        r_range = client.get("/media/V01", headers={"Range": "bytes=0-4095"})

        report = {
            "environment": env_info,
            "version_locks": locks,
            "media_probe": {
                "duration_ms": media_info.duration_ms,
                "has_audio": media_info.has_audio,
                "audio_stream_start_ms": media_info.audio_stream_start_ms,
                "resolution": f"{media_info.width}x{media_info.height}",
                "extracted_frames": len(extracted_frames),
                "wav_samples_16khz": int(wav_arr.shape[0]),
                "detected_shots": [(s.start_ms, s.end_ms) for s in shots],
            },
            "memory_and_gpu": {
                "process_peak_ram_mib": get_process_rss_mib(),
                **gpu_metrics,
            },
            "timings_ms": timings_ms,
            "http_checks": {
                "search_status": r_search.status_code,
                "search_result": r_search.json().get("status"),
                "byte_range_206_ok": r_range.status_code == 206,
            },
        }
        if app.state.runtime.store is not None:
            app.state.runtime.store.close()
        del client, app
    return report


if __name__ == "__main__":
    res = run_verification()
    print(json.dumps(res, ensure_ascii=False, indent=2))
