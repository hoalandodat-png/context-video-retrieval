"""Kiểm tra môi trường chạy cục bộ, đo trần độ phủ lưới cửa sổ và in mã băm phiên bản."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys

from sir.contracts import QueryLabel
from sir.evaluate import load_labels_jsonl
from sir.ingest import resolve_ffmpeg_binary
from sir.search import compute_tiou
from sir.storage import generate_sliding_windows, sha256_file


def check_environment(project_root: Path | None = None) -> dict[str, object]:
    """Kiểm tra môi trường Windows (Python 3.11/3.12, SQLite FTS5, FFmpeg/FFprobe, GPU CUDA, .venv-ocr)."""
    root = (project_root or Path(__file__).resolve().parent.parent).resolve()

    # Kiểm tra SQLite FTS5 với unicode61 tokenchars '_'
    fts5_ok = False
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE t USING fts5(a, b, tokenize=\"unicode61 remove_diacritics 0 tokenchars '_'\")"
        )
        conn.execute("INSERT INTO t VALUES ('ga_bến bến_thành', 'ga_ben ben_thanh')")
        cnt = conn.execute("SELECT COUNT(*) FROM t WHERE t MATCH '\"bến_thành\"'").fetchone()[0]
        fts5_ok = cnt == 1
    finally:
        conn.close()

    # Kiểm tra FFmpeg & FFprobe
    ffmpeg_bin = resolve_ffmpeg_binary("ffmpeg")
    ffprobe_bin = resolve_ffmpeg_binary("ffprobe")
    ffmpeg_ver = None
    try:
        r = subprocess.run([ffmpeg_bin, "-version"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            ffmpeg_ver = r.stdout.splitlines()[0].strip()
    except Exception:
        ffmpeg_ver = None

    ffprobe_ver = None
    try:
        r = subprocess.run([ffprobe_bin, "-version"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            ffprobe_ver = r.stdout.splitlines()[0].strip()
    except Exception:
        ffprobe_ver = None

    # Kiểm tra PyTorch & CUDA GPU
    torch_info: dict[str, object] = {"installed": False}
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        vram_mib = (
            int(round(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)))
            if cuda_ok
            else 0
        )
        matmul_ok = False
        if cuda_ok:
            a = torch.randn((256, 256), device="cuda", dtype=torch.float16)
            c = a @ a.T
            torch.cuda.synchronize()
            matmul_ok = bool(c.shape == (256, 256))
        torch_info = {
            "installed": True,
            "version": torch.__version__,
            "cuda_available": cuda_ok,
            "cuda_version": torch.version.cuda,
            "gpu_name": gpu_name,
            "vram_mib": vram_mib,
            "gpu_fp16_matmul_ok": matmul_ok,
        }
    except ImportError:
        pass

    # Kiểm tra môi trường .venv-ocr
    ocr_py = root / ".venv-ocr" / "Scripts" / "python.exe"
    ocr_ready = False
    if ocr_py.is_file():
        try:
            r = subprocess.run(
                [str(ocr_py), "-c", "import paddleocr; print(paddleocr.__version__)"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            ocr_ready = r.returncode == 0
        except Exception:
            ocr_ready = False

    return {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "sqlite_version": sqlite3.sqlite_version,
        "fts5_bigram_ok": fts5_ok,
        "ffmpeg": ffmpeg_ver,
        "ffprobe": ffprobe_ver,
        "torch": torch_info,
        "venv_ocr_ready": ocr_ready,
    }


def measure_window_coverage_ceiling(
    labels: list[QueryLabel],
    video_durations_ms: dict[str, int],
    *,
    window_ms: int = 8000,
    stride_ms: int = 4000,
) -> dict[str, object]:
    """Đo trần lý thuyết `tIoU >= 0,5` và `0,7` của lưới cửa sổ trượt trên các câu có đáp án."""
    pos_labels = [lbl for lbl in labels if lbl.kind != "none"]
    if not pos_labels:
        return {"window_ms": window_ms, "stride_ms": stride_ms, "positive_queries": 0}

    grids = {
        vid: generate_sliding_windows(dur, window_ms=window_ms, stride_ms=stride_ms)
        for vid, dur in video_durations_ms.items()
    }
    hit_05 = 0
    hit_07 = 0
    by_kind_05: dict[str, list[int]] = {}

    for lbl in pos_labels:
        best_tiou = 0.0
        for ans in lbl.answers:
            for ws, we in grids.get(ans.vid, [(0, max(ans.end_ms, window_ms))]):
                best_tiou = max(best_tiou, compute_tiou(ws, we, ans.start_ms, ans.end_ms))
        ok05 = 1 if best_tiou >= 0.5 else 0
        ok07 = 1 if best_tiou >= 0.7 else 0
        hit_05 += ok05
        hit_07 += ok07
        by_kind_05.setdefault(lbl.kind, [0, 0])
        by_kind_05[lbl.kind][0] += ok05
        by_kind_05[lbl.kind][1] += 1

    return {
        "window_ms": window_ms,
        "stride_ms": stride_ms,
        "positive_queries": len(pos_labels),
        "ceiling_05": f"{hit_05}/{len(pos_labels)}",
        "ceiling_07": f"{hit_07}/{len(pos_labels)}",
        "by_kind_05": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_kind_05.items())},
    }


def compute_version_locks(project_root: Path) -> dict[str, str]:
    """Sinh mã băm SHA-256 rút gọn (12 ký tự) cho bộ chấm, cấu hình và mã nguồn."""
    locks: dict[str, str] = {}
    eval_file = project_root / "sir" / "evaluate.py"
    if eval_file.is_file():
        locks["evaluator_sha12"] = sha256_file(eval_file)[:12]

    for cfg_name in ("A1", "B1", "D1"):
        p = project_root / "configs" / f"{cfg_name}.yaml"
        if p.is_file():
            locks[f"config_{cfg_name}_sha12"] = sha256_file(p)[:12]

    sir_hash = hashlib.sha256()
    for py_f in sorted((project_root / "sir").glob("*.py")):
        sir_hash.update(py_f.read_bytes())
    locks["sir_package_sha12"] = sir_hash.hexdigest()[:12]
    return locks


def main() -> None:
    parser = argparse.ArgumentParser(description="Chẩn đoán môi trường, độ phủ cửa sổ và khóa phiên bản")
    parser.add_argument("--env", action="store_true", help="Kiểm tra Python, FTS5, FFmpeg, CUDA và .venv-ocr")
    parser.add_argument("--locks", action="store_true", help="In mã băm phiên bản hiện tại")
    parser.add_argument("--coverage-labels", default="", help="Đo trần lưới cửa sổ trên tệp nhãn JSONL")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.env or (not args.locks and not args.coverage_labels):
        print(json.dumps(check_environment(root), ensure_ascii=False, indent=2))
    if args.locks:
        print(json.dumps(compute_version_locks(root), ensure_ascii=False, indent=2))
    if args.coverage_labels:
        lbls = load_labels_jsonl(args.coverage_labels)
        durs = {ans.vid: max(180_000, ans.end_ms + 10_000) for l in lbls for ans in l.answers}
        for w_ms, s_ms in ((4000, 2000), (8000, 4000), (16000, 8000)):
            print(
                json.dumps(
                    measure_window_coverage_ceiling(lbls, durs, window_ms=w_ms, stride_ms=s_ms),
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
