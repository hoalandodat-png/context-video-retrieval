"""Kiểm thử mô-đun chẩn đoán (`sir.diagnostics`) và bộ đọc WAV PCM 16 kHz (`read_wav_mono_16k_float32`)."""

from pathlib import Path
import struct
import wave

import numpy as np

from sir.contracts import GroundTruthSpan, QueryLabel
from sir.diagnostics import (
    check_environment,
    compute_version_locks,
    measure_window_coverage_ceiling,
)
from sir.encoders import read_wav_mono_16k_float32


def test_diagnostics_env_coverage_and_version_locks() -> None:
    root = Path(__file__).resolve().parent.parent
    env = check_environment(root)
    assert env["fts5_bigram_ok"] is True
    assert env["python"].startswith("3.12")

    locks = compute_version_locks(root)
    assert len(locks["evaluator_sha12"]) == 12
    assert len(locks["config_D1_sha12"]) == 12
    assert len(locks["sir_package_sha12"]) == 12

    labels = [
        QueryLabel(
            qid="D001",
            split="dev",
            kind="image",
            query="Cảnh mở sổ xanh",
            answers=[GroundTruthSpan(vid="V01", start_ms=32_000, end_ms=40_000)],
        ),
        QueryLabel(
            qid="D041",
            split="dev",
            kind="none",
            query="Câu không có cảnh",
            answers=[],
        ),
    ]
    cov = measure_window_coverage_ceiling(labels, {"V01": 60_000}, window_ms=8000, stride_ms=4000)
    assert cov["ceiling_05"] == "1/1"
    assert cov["ceiling_07"] == "1/1"


def test_read_wav_mono_16k_float32(tmp_path: Path) -> None:
    wav_p = tmp_path / "sample16k.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        samples = [0, 16384, -16384, 32767]
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    arr = read_wav_mono_16k_float32(wav_p)
    assert arr.dtype == np.float32
    assert arr.shape == (4,)
    assert abs(float(arr[1]) - 0.5) < 1e-4
