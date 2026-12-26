"""Kiểm tra danh mục nguồn video, phân bố nhãn JSONL và độ đồng thuận gán lại sau 48h."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.contracts import QueryLabel
from sir.evaluate import load_labels_jsonl
from sir.ingest import load_source_manifest_csv, probe_media_info
from sir.search import compute_tiou


DEV_VIDS_EXPECTED = {"V01", "V02", "V07", "V08", "V13", "V14", "V19", "V20", "V25", "V26"}
TEST_VIDS_EXPECTED = {
    "V03", "V04", "V05", "V06",
    "V09", "V10", "V11", "V12",
    "V15", "V16", "V17", "V18",
    "V21", "V22", "V23", "V24",
    "V27", "V28", "V29", "V30",
}

EXPECTED_PAIRS_TEST = {
    "P01": ("T001", "T062"),
    "P02": ("T028", "T066"),
    "P03": ("T055", "T070"),
}


def audit_manifests(dev_csv: Path, test_csv: Path, data_root: Path, check_mp4: bool = False) -> dict[str, object]:
    dev_recs = load_source_manifest_csv(dev_csv, data_root)
    test_recs = load_source_manifest_csv(test_csv, data_root)

    dev_vids = {r.vid for r in dev_recs}
    test_vids = {r.vid for r in test_recs}
    if dev_vids != DEV_VIDS_EXPECTED:
        raise ValueError(f"Tập Dev lệch danh sách chuẩn: {sorted(dev_vids)} != {sorted(DEV_VIDS_EXPECTED)}")
    if test_vids != TEST_VIDS_EXPECTED:
        raise ValueError(f"Tập Test lệch danh sách chuẩn: {sorted(test_vids)} != {sorted(TEST_VIDS_EXPECTED)}")

    dev_groups = {r.source_group for r in dev_recs}
    test_groups = {r.source_group for r in test_recs}
    leaked_groups = sorted(dev_groups & test_groups)
    if leaked_groups:
        raise ValueError(f"RÒ RỈ NHÓM NGUỒN GIỮA DEV VÀ TEST: {leaked_groups}")

    probed_count = 0
    for r in dev_recs + test_recs:
        mp4 = data_root / r.rel_path
        if check_mp4 or mp4.is_file():
            info = probe_media_info(mp4)
            if not (180_000 <= info.duration_ms <= 300_000):
                raise ValueError(
                    f"Video {r.vid} có thời lượng {info.duration_ms/1000:.1f}s nằm ngoài chuẩn [180s, 300s]"
                )
            probed_count += 1

    return {
        "dev_videos": len(dev_recs),
        "test_videos": len(test_recs),
        "shared_source_groups": leaked_groups,
        "probed_mp4_files": probed_count,
        "anti_leakage_ok": True,
    }


def audit_label_split(labels: list[QueryLabel], expected_split: str) -> dict[str, object]:
    counts = Counter(l.kind for l in labels)
    if expected_split == "dev":
        expected_counts = {"order": 10, "image": 10, "speech": 10, "ocr": 10, "none": 8}
    elif expected_split == "test":
        expected_counts = {"order": 15, "image": 15, "speech": 15, "ocr": 15, "none": 12}
        by_qid = {l.qid: l for l in labels}
        for pid, (pos_id, neg_id) in EXPECTED_PAIRS_TEST.items():
            if by_qid.get(pos_id) is None or by_qid[pos_id].pair_id != pid or by_qid[pos_id].kind != "order":
                raise ValueError(f"Lỗi cặp {pid} ở câu thuận {pos_id}")
            if by_qid.get(neg_id) is None or by_qid[neg_id].pair_id != pid or by_qid[neg_id].kind != "none":
                raise ValueError(f"Lỗi cặp {pid} ở câu đảo {neg_id}")
    else:
        expected_counts = dict(counts)

    if dict(counts) != expected_counts:
        raise ValueError(f"Phân bố nhóm câu {expected_split} lệch chuẩn: {dict(counts)} != {expected_counts}")
    return {"split": expected_split, "total": len(labels), "counts": dict(counts)}


def compare_blind_relabel_48h(primary: list[QueryLabel], relabeled: list[QueryLabel]) -> dict[str, object]:
    """Tính `tIoU` trung bình giữa bản gán lần đầu và bản gán lại độc lập sau 48h."""
    prim_map = {l.qid: l for l in primary}
    tious: list[float] = []
    flagged_below_07: list[dict[str, object]] = []

    for r_lbl in relabeled:
        p_lbl = prim_map.get(r_lbl.qid)
        if p_lbl is None or not p_lbl.answers or not r_lbl.answers:
            continue
        p_ans = p_lbl.answers[0]
        r_ans = r_lbl.answers[0]
        tiou = compute_tiou(p_ans.start_ms, p_ans.end_ms, r_ans.start_ms, r_ans.end_ms) if p_ans.vid == r_ans.vid else 0.0
        tious.append(tiou)
        if tiou < 0.7:
            flagged_below_07.append(
                {
                    "qid": r_lbl.qid,
                    "primary": (p_ans.vid, p_ans.start_ms, p_ans.end_ms),
                    "relabeled": (r_ans.vid, r_ans.start_ms, r_ans.end_ms),
                    "tiou": round(tiou, 4),
                }
            )

    mean_tiou = round(sum(tious) / len(tious), 4) if tious else 0.0
    return {
        "checked_queries": len(tious),
        "mean_tiou": mean_tiou,
        "at_least_07_count": sum(1 for v in tious if v >= 0.7),
        "flagged_for_review": flagged_below_07,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm định danh mục 30 video và nhãn JSONL")
    parser.add_argument("--dev-csv", default="data/dev.csv")
    parser.add_argument("--test-csv", default="data/test.csv")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--dev-labels", default="")
    parser.add_argument("--test-labels", default="")
    parser.add_argument("--relabel-48h", default="")
    args = parser.parse_args()

    out: dict[str, object] = {
        "manifests": audit_manifests(Path(args.dev_csv), Path(args.test_csv), Path(args.data_root))
    }
    prim_all: list[QueryLabel] = []
    if args.dev_labels and Path(args.dev_labels).is_file():
        dl = load_labels_jsonl(args.dev_labels)
        prim_all.extend(dl)
        out["dev_labels"] = audit_label_split(dl, "dev")
    if args.test_labels and Path(args.test_labels).is_file():
        tl = load_labels_jsonl(args.test_labels)
        prim_all.extend(tl)
        out["test_labels"] = audit_label_split(tl, "test")
    if args.relabel_48h and Path(args.relabel_48h).is_file() and prim_all:
        rl = load_labels_jsonl(args.relabel_48h)
        out["blind_relabel_48h"] = compare_blind_relabel_48h(prim_all, rl)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
