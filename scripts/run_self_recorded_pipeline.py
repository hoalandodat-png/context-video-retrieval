"""Điều phối trọn chu trình tập video tự quay độc lập V01-V30 (Dev + gán lại mù 48h + khóa 1 lần locked-test).

Các giai đoạn tuần tự:
  1. `status`: kiểm tra tiến độ quay trong `data/raw/` (độ dài 180-300s, luồng tiếng),
     tiến độ nhãn (`labels/dev.jsonl`, `labels/test.jsonl`, `labels/relabel_48h.jsonl`)
     và trạng thái chỉ mục `index/dev-v1`, `index/test-v1`.
  2. `normalize-raw`: chuẩn hóa các tệp `V01..V30` trong `data/raw/` (.mp4/.mov/.mkv/.webm)
     sang `data/playback/Vxx.mp4` chuẩn 30 fps CFR + faststart và cập nhật `duration_ms`, `sha256`
     vào `data/dev.csv`, `data/test.csv`.
  3. `ingest-dev`: lập chỉ mục `index/dev-v1` (10 video Dev) và kiểm tra toàn vẹn `SHA-256`.
  4. `validate-labels`: kiểm định danh mục chống rò rỉ `source_group`, đủ 48 câu Dev, 72 câu Test
     (3 cặp thuận/đảo P01..P03) và độ đồng thuận gán lại mù 48h (`mean tIoU >= 0.70`).
  5. `eval-dev`: chạy đủ 10 cấu hình `A1..D1` (có dấu & không dấu) và báo cáo phân tích lỗi trên `Dev`.
  6. `locked-test`: kiểm tra đủ mọi khóa an toàn (20 MP4 Test, 72 nhãn Test, gán lại mù 48h đạt >= 0.70),
     lưu khóa phiên bản, dựng `index/test-v1` và chấm khóa ĐÚNG 1 LẦN xuất kết quả vào `runs/test_final/`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.validate_corpus_and_labels import (
    DEV_VIDS_EXPECTED,
    TEST_VIDS_EXPECTED,
    audit_label_split,
    audit_manifests,
    compare_blind_relabel_48h,
)
from sir.evaluate import load_labels_jsonl
from sir.ingest import build_ffmpeg_playback_cmd, load_source_manifest_csv, probe_media_info
from sir.storage import sha256_file

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".MP4", ".MOV")


def _find_video_file(data_root: Path, vid: str) -> Path | None:
    for sub in ("playback", "raw"):
        folder = data_root / sub
        if not folder.is_dir():
            continue
        for ext in VIDEO_EXTS:
            cand = folder / f"{vid}{ext}"
            if cand.is_file():
                return cand
    return None


def inspect_self_recorded_status(root: Path = ROOT, data_root: Path | None = None) -> dict[str, Any]:
    d_root = data_root or (root / "data")
    dev_csv = d_root / "dev.csv"
    test_csv = d_root / "test.csv"
    labels_dir = root / "labels"

    manifest_audit = audit_manifests(dev_csv, test_csv, d_root, check_mp4=False)

    dev_files: dict[str, dict[str, Any]] = {}
    test_files: dict[str, dict[str, Any]] = {}
    duration_warnings: list[str] = []

    for split_name, expected_vids, bucket in (
        ("dev", sorted(DEV_VIDS_EXPECTED), dev_files),
        ("test", sorted(TEST_VIDS_EXPECTED), test_files),
    ):
        for vid in expected_vids:
            fp = _find_video_file(d_root, vid)
            if fp is None:
                continue
            entry: dict[str, Any] = {"path": str(fp.relative_to(root)) if fp.is_relative_to(root) else str(fp)}
            try:
                info = probe_media_info(fp)
                entry["duration_s"] = round(info.duration_ms / 1000.0, 1)
                entry["fps"] = round(info.fps, 2)
                entry["has_audio"] = bool(info.has_audio)
                ok_dur = 180_000 <= info.duration_ms <= 300_000
                entry["duration_ok"] = ok_dur
                if not ok_dur:
                    duration_warnings.append(f"{vid} ({split_name}): {entry['duration_s']}s ngoài chuẩn 180-300s")
                if not info.has_audio:
                    duration_warnings.append(f"{vid} ({split_name}): không có luồng âm thanh")
            except Exception as exc:
                entry["probe_error"] = str(exc)
                duration_warnings.append(f"{vid} ({split_name}): lỗi ffprobe ({exc})")
            bucket[vid] = entry

    missing_dev = [v for v in sorted(DEV_VIDS_EXPECTED) if v not in dev_files]
    missing_test = [v for v in sorted(TEST_VIDS_EXPECTED) if v not in test_files]

    def _count_jsonl(p: Path) -> int:
        if not p.is_file():
            return 0
        return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())

    dev_lbl_p = labels_dir / "dev.jsonl"
    test_lbl_p = labels_dir / "test.jsonl"
    rel_lbl_p = labels_dir / "relabel_48h.jsonl"

    relabel_summary: dict[str, Any] | None = None
    if rel_lbl_p.is_file() and (dev_lbl_p.is_file() or test_lbl_p.is_file()):
        prim = []
        if dev_lbl_p.is_file():
            prim.extend(load_labels_jsonl(dev_lbl_p))
        if test_lbl_p.is_file():
            prim.extend(load_labels_jsonl(test_lbl_p))
        rel = load_labels_jsonl(rel_lbl_p)
        relabel_summary = compare_blind_relabel_48h(prim, rel)

    dev_idx_ready = (root / "index" / "dev-v1" / "manifest.json").is_file()
    test_idx_ready = (root / "index" / "test-v1" / "manifest.json").is_file()
    locked_test_done = (root / "runs" / "test_final" / "locked_test_summary.json").is_file()

    return {
        "anti_leakage_ok": manifest_audit["anti_leakage_ok"],
        "videos": {
            "dev_found": len(dev_files),
            "dev_expected": len(DEV_VIDS_EXPECTED),
            "test_found": len(test_files),
            "test_expected": len(TEST_VIDS_EXPECTED),
            "missing_dev": missing_dev,
            "missing_test": missing_test,
            "duration_warnings": duration_warnings,
        },
        "labels": {
            "dev_saved": _count_jsonl(dev_lbl_p),
            "dev_expected": 48,
            "test_saved": _count_jsonl(test_lbl_p),
            "test_expected": 72,
            "relabel_48h_saved": _count_jsonl(rel_lbl_p),
            "relabel_48h_expected": 20,
            "relabel_48h_agreement": relabel_summary,
        },
        "indexes": {
            "dev_v1_ready": dev_idx_ready,
            "test_v1_ready": test_idx_ready,
            "locked_test_done": locked_test_done,
        },
        "ready_for_locked_test": (
            len(missing_test) == 0
            and len(duration_warnings) == 0
            and _count_jsonl(test_lbl_p) == 72
            and relabel_summary is not None
            and relabel_summary["checked_queries"] >= 20
            and relabel_summary["mean_tiou"] >= 0.70
        ),
    }


def _update_manifest_csv(csv_path: Path, data_root: Path) -> int:
    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        for row in reader:
            rows.append(dict(row))

    updated = 0
    for row in rows:
        mp4 = data_root / row["rel_path"]
        if mp4.is_file():
            info = probe_media_info(mp4)
            row["duration_ms"] = str(info.duration_ms)
            row["sha256"] = sha256_file(mp4)
            updated += 1

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return updated


def run_normalize_raw(root: Path, data_root: Path, *, overwrite: bool = False) -> None:
    raw_dir = data_root / "raw"
    pb_dir = data_root / "playback"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pb_dir.mkdir(parents=True, exist_ok=True)

    all_vids = sorted(DEV_VIDS_EXPECTED | TEST_VIDS_EXPECTED)
    converted = 0
    for vid in all_vids:
        src = None
        for ext in VIDEO_EXTS:
            cand = raw_dir / f"{vid}{ext}"
            if cand.is_file():
                src = cand
                break
        if src is None:
            continue
        dst = pb_dir / f"{vid}.mp4"
        if dst.is_file() and not overwrite:
            print(f"[SKIP] {vid}: đã có {dst.relative_to(root)}")
            continue
        t0 = time.perf_counter()
        cmd = build_ffmpeg_playback_cmd(src, dst)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg chuẩn hóa {vid} thất bại: {proc.stderr[-300:]}")
        info = probe_media_info(dst)
        flag = "OK" if 180_000 <= info.duration_ms <= 300_000 else "CẢNH BÁO NGOÀI 180-300s"
        print(f"[NORM] {vid}: {info.duration_ms/1000:.1f}s ({info.fps:.2f} fps) -> {dst.name} ({time.perf_counter()-t0:.1f}s) [{flag}]")
        converted += 1

    n_dev = _update_manifest_csv(data_root / "dev.csv", data_root)
    n_test = _update_manifest_csv(data_root / "test.csv", data_root)
    print(f"[DONE] Chuẩn hóa mới {converted} video | Cập nhật manifest: Dev {n_dev}/10, Test {n_test}/20.")


def _run_py(args_list: list[str]) -> None:
    cmd = [sys.executable, *args_list]
    print("[CMD]", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=str(ROOT))
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def run_ingest_split(
    root: Path,
    split: str,
    *,
    encoder_tier: str = "base",
    text_encoder_id: str = "intfloat/multilingual-e5-base",
) -> None:
    d_root = root / "data"
    manifest = d_root / f"{split}.csv"
    out_dir = root / "index" / f"{split}-v1"
    enc_id = (
        "google/siglip2-so400m-patch14-384"
        if encoder_tier == "so400m"
        else "google/siglip2-base-patch16-224"
    )
    recs = load_source_manifest_csv(manifest, d_root)
    missing = [r.vid for r in recs if _find_video_file(d_root, r.vid) is None]
    if missing:
        raise RuntimeError(f"Thiếu {len(missing)} video của tập {split} trong data/raw/ hoặc data/playback/: {missing}")

    _run_py(
        [
            "-m", "sir.ingest",
            "--manifest", str(manifest),
            "--raw-dir", str(d_root / "raw"),
            "--out", str(out_dir),
            "--encoder", enc_id,
            "--auto-asr",
            "--auto-ocr",
            "--hybrid-text-encoder", text_encoder_id,
        ]
    )
    check_args = ["-m", "sir.check", "--index", str(out_dir)]
    if split == "dev" and (root / "configs" / "canary_dev.json").is_file():
        check_args.extend(["--canary", str(root / "configs" / "canary_dev.json")])
    _run_py(check_args)


def run_validate_all(root: Path, *, require_48h_pass: bool = False) -> dict[str, Any]:
    d_root = root / "data"
    out: dict[str, Any] = {
        "manifests": audit_manifests(d_root / "dev.csv", d_root / "test.csv", d_root, check_mp4=True)
    }
    prim = []
    dev_p = root / "labels" / "dev.jsonl"
    test_p = root / "labels" / "test.jsonl"
    rel_p = root / "labels" / "relabel_48h.jsonl"

    if dev_p.is_file():
        dl = load_labels_jsonl(dev_p)
        out["dev_labels"] = audit_label_split(dl, "dev")
        prim.extend(dl)
    if test_p.is_file():
        tl = load_labels_jsonl(test_p)
        out["test_labels"] = audit_label_split(tl, "test")
        prim.extend(tl)
    if rel_p.is_file() and prim:
        rl = load_labels_jsonl(rel_p)
        ag = compare_blind_relabel_48h(prim, rl)
        out["blind_relabel_48h"] = ag
        if require_48h_pass:
            if ag["checked_queries"] < 20:
                raise RuntimeError(f"Chưa đủ 20 câu gán lại mù 48h (hiện có {ag['checked_queries']}/20)")
            if ag["mean_tiou"] < 0.70:
                raise RuntimeError(
                    f"Độ đồng thuận gán lại mù 48h chưa đạt chuẩn >= 0.70 (hiện tại {ag['mean_tiou']:.4f}). "
                    f"Rà lại các câu dưới 0.70: {ag['flagged_for_review']}"
                )
    elif require_48h_pass:
        raise RuntimeError("Thiếu tệp labels/relabel_48h.jsonl để xác minh đồng thuận gán lại mù 48h.")

    out_path = root / "runs" / "v01_v30_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


def run_eval_dev(root: Path) -> None:
    if not (root / "index" / "dev-v1" / "manifest.json").is_file():
        raise RuntimeError("Chưa có index/dev-v1. Chạy `--stage ingest-dev` trước.")
    if not (root / "labels" / "dev.jsonl").is_file():
        raise RuntimeError("Chưa có labels/dev.jsonl. Gán đủ 48 câu trên `python -m sir.labeler` trước.")
    _run_py(
        [
            "scripts/run_experiments.py",
            "--mode", "dev-ablation",
            "--index", "index/dev-v1",
            "--labels", "labels/dev.jsonl",
            "--out-dir", "runs/dev_eval/accented",
        ]
    )
    _run_py(
        [
            "scripts/run_experiments.py",
            "--mode", "dev-ablation",
            "--index", "index/dev-v1",
            "--labels", "labels/dev.jsonl",
            "--no-diacritics",
            "--out-dir", "runs/dev_eval/unaccented",
        ]
    )
    _run_py(
        [
            "scripts/run_robustness_and_error_report.py",
            "--index", "index/dev-v1",
            "--labels", "labels/dev.jsonl",
            "--out-dir", "runs/dev_eval/robustness",
        ]
    )


def run_locked_test(root: Path, *, encoder_tier: str = "base", text_encoder_id: str = "intfloat/multilingual-e5-base", force: bool = False) -> None:
    out_dir = root / "runs" / "test_final"
    if (out_dir / "locked_test_summary.json").is_file() and not force:
        raise RuntimeError(
            "Tập Test đã được chấm khóa tại runs/test_final/. Không chạy lại để giữ nguyên tắc locked-test (truyền --force nếu cố ý ghi đè)."
        )
    if not (root / "labels" / "test.jsonl").is_file():
        raise RuntimeError("Thiếu labels/test.jsonl (72 câu Test).")

    # Bắt buộc đạt chuẩn chống rò rỉ + 72 nhãn Test + đồng thuận gán lại mù 48h >= 0.70
    run_validate_all(root, require_48h_pass=True)

    # Lưu mã khóa phiên bản trước khi mở tập Test
    out_dir.mkdir(parents=True, exist_ok=True)
    locks_txt = subprocess.check_output([sys.executable, "-m", "sir.diagnostics", "--locks"], cwd=str(root), text=True)
    (out_dir / "version_locks.txt").write_text(locks_txt, encoding="utf-8")

    if not (root / "index" / "test-v1" / "manifest.json").is_file() or force:
        run_ingest_split(root, "test", encoder_tier=encoder_tier, text_encoder_id=text_encoder_id)

    _run_py(
        [
            "scripts/run_experiments.py",
            "--mode", "locked-test",
            "--index", "index/test-v1",
            "--labels", "labels/test.jsonl",
            "--out-dir", str(out_dir),
        ]
    )
    print(f"[LOCKED-TEST DONE] Kết quả chấm khóa 1 lần đã xuất tại: {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Điều phối quy trình bộ video tự quay V01-V30 và locked-test")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["status", "normalize-raw", "ingest-dev", "validate-labels", "eval-dev", "locked-test"],
    )
    parser.add_argument("--encoder", choices=["base", "so400m"], default="base")
    parser.add_argument("--text-encoder", default="intfloat/multilingual-e5-base")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage == "status":
        print(json.dumps(inspect_self_recorded_status(ROOT), ensure_ascii=False, indent=2))
    elif args.stage == "normalize-raw":
        run_normalize_raw(ROOT, ROOT / "data", overwrite=args.overwrite)
    elif args.stage == "ingest-dev":
        run_ingest_split(ROOT, "dev", encoder_tier=args.encoder, text_encoder_id=args.text_encoder)
    elif args.stage == "validate-labels":
        run_validate_all(ROOT, require_48h_pass=False)
    elif args.stage == "eval-dev":
        run_eval_dev(ROOT)
    elif args.stage == "locked-test":
        run_locked_test(ROOT, encoder_tier=args.encoder, text_encoder_id=args.text_encoder, force=args.force)


if __name__ == "__main__":
    main()
