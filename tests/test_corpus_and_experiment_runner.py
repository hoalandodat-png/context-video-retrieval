"""Kiểm thử bộ kiểm định danh mục/nhãn (`validate_corpus_and_labels`) và bộ xuất 3 khối TSV Excel (`run_experiments`)."""

import json
from pathlib import Path

import pytest

from scripts.run_experiments import run_dev_ablation_suite, run_ext_ablation_suite, run_locked_test_for_excel
from scripts.validate_corpus_and_labels import audit_manifests, compare_blind_relabel_48h
from sir.contracts import GroundTruthSpan, QueryLabel
from sir.encoders import DeterministicBagEncoder
from sir.storage import FrameRecord, RawEvidenceRecord, VideoRecord, build_index_atomic


def test_audit_manifests_and_48h_blind_relabel_agreement() -> None:
    root = Path(__file__).resolve().parent.parent
    m_res = audit_manifests(root / "data" / "dev.csv", root / "data" / "test.csv", root / "data")
    assert m_res["dev_videos"] == 10
    assert m_res["test_videos"] == 20
    assert m_res["anti_leakage_ok"] is True

    prim = [
        QueryLabel(
            qid="D002",
            split="dev",
            kind="image",
            query="Cảnh sổ xanh",
            answers=[GroundTruthSpan(vid="V01", start_ms=30_000, end_ms=40_000)],
        ),
        QueryLabel(
            qid="D005",
            split="dev",
            kind="order",
            query="Dán nhãn rồi gấp sổ",
            answers=[
                GroundTruthSpan(
                    vid="V02",
                    start_ms=10_000,
                    end_ms=24_000,
                    events_ms=[(10_000, 15_000), (18_000, 24_000)],
                )
            ],
        ),
    ]
    relabeled = [
        QueryLabel(
            qid="D002",
            split="dev",
            kind="image",
            query="Cảnh sổ xanh",
            answers=[GroundTruthSpan(vid="V01", start_ms=31_000, end_ms=40_000)],  # tIoU = 9/10 = 0.9 >= 0.7
        ),
        QueryLabel(
            qid="D005",
            split="dev",
            kind="order",
            query="Dán nhãn rồi gấp sổ",
            answers=[
                GroundTruthSpan(
                    vid="V02",
                    start_ms=16_000,
                    end_ms=28_000,  # tIoU = 8/18 = 0.444 < 0.7 -> phải bị gắn cờ review!
                    events_ms=[(16_000, 19_000), (21_000, 28_000)],
                )
            ],
        ),
    ]
    agree = compare_blind_relabel_48h(prim, relabeled)
    assert agree["checked_queries"] == 2
    assert agree["at_least_07_count"] == 1
    assert len(agree["flagged_for_review"]) == 1
    assert agree["flagged_for_review"][0]["qid"] == "D005"


def test_experiment_runner_outputs_exact_excel_lanchay_3_tsv_blocks(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    enc = DeterministicBagEncoder(dim=64)
    idx_dir = build_index_atomic(
        tmp_path / "index" / "test-mini",
        version="test-mini",
        split="test",
        encoder_id=enc.encoder_id,
        videos=[VideoRecord("V03", "playback/V03.mp4", 60_000, "SG_T1", "test", "Tu quay", "sha")],
        frames=[FrameRecord("V03", s * 1000, f"V03_{s:04d}.jpg") for s in range(60)],
        frame_vectors=enc.encode_texts(
            [
                "đặt bút đỏ lên vở" if 10 <= s < 15 else ("gạch chân chữ" if 18 <= s < 23 else "bàn học")
                for s in range(60)
            ]
        ),
        evidences=[RawEvidenceRecord("V03", "OCR", 30_000, 34_000, "ĐỀ SỐ 12", conf=0.95)],
        text_encoder_id=enc.model_id,
        asr_text_vectors=None,
    )

    labels_file = tmp_path / "mini_test.jsonl"
    labels_file.write_text(
        "\n".join(
            [
                '{"qid":"T001","split":"test","kind":"order","query":"Đặt bút đỏ lên vở rồi gạch chân chữ","pair_id":"P01","answers":[{"vid":"V03","start_ms":10000,"end_ms":23000,"events_ms":[[10000,15000],[18000,23000]]}]}',
                '{"qid":"T003","split":"test","kind":"ocr","query":"ĐỀ SỐ 12","pair_id":null,"answers":[{"vid":"V03","start_ms":28000,"end_ms":36000}]}',
                '{"qid":"T062","split":"test","kind":"none","query":"Gạch chân chữ trước khi đặt bút đỏ lên vở","pair_id":"P01","answers":[]}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_runs = tmp_path / "runs"
    md_tbl = run_dev_ablation_suite(idx_dir, labels_file, root / "configs", out_runs)
    assert "**D1**" in md_tbl

    summary = run_locked_test_for_excel(idx_dir, labels_file, root / "configs", out_runs)
    assert summary["pair_results"]["P01"] is True

    # Kiểm tra chính xác số cột và quy tắc để trống Order@1 trên 3 tệp TSV dán vào sheet `Lần chạy`
    b1_rows = [r.split("\t") for r in (out_runs / "Lanchay_C7_K78_status.tsv").read_text("utf-8").splitlines()]
    b2_rows = [r.split("\t") for r in (out_runs / "Lanchay_M7_O78_latency.tsv").read_text("utf-8").splitlines()]
    b3_rows = [r.split("\t") for r in (out_runs / "Lanchay_Q7_V66_metrics.tsv").read_text("utf-8").splitlines()]

    assert len(b1_rows) == 3 and all(len(r) == 9 for r in b1_rows)
    assert len(b2_rows) == 3 and all(len(r) == 3 and all(float(v) > 0 for v in r) for r in b2_rows)
    # b3 chỉ chứa 2 câu dương (T001 order có cột V='1', T003 ocr bắt buộc có cột V='')
    assert len(b3_rows) == 2 and all(len(r) == 6 for r in b3_rows)
    assert b3_rows[0][5] == "1"
    assert b3_rows[1][5] == ""


def test_external_report_is_separate_and_rejects_wrong_split(tmp_path: Path) -> None:
    enc = DeterministicBagEncoder(dim=64)
    configs = Path(__file__).resolve().parents[1] / "configs"
    idx = build_index_atomic(
        tmp_path / "ext-mini", version="ext-mini", split="ext", encoder_id=enc.encoder_id,
        videos=[VideoRecord("EXT", "test.mp4", 12000, "G1", "ext", "Tự quay", "sha")],
        frames=[FrameRecord("EXT", s * 1000, f"{s}.jpg") for s in range(12)],
        frame_vectors=enc.encode_texts(["mở hộp"] * 6 + ["lấy bút"] * 6),
        evidences=[],
    )
    label = QueryLabel(
        qid="PUB01", split="ext", kind="order", query="Mở hộp rồi lấy bút", pair_id="P01",
        answers=[GroundTruthSpan(vid="EXT", start_ms=0, end_ms=12000, events_ms=[(0, 6000), (6000, 12000)])],
    )
    out = tmp_path / "ext-report"
    path = tmp_path / "labels.jsonl"
    path.write_text(label.model_copy(update={"split": "test"}).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="split=ext"):
        run_ext_ablation_suite(idx, path, configs, out)
    assert not out.exists()
    path.write_text(label.model_dump_json(), encoding="utf-8")
    run_ext_ablation_suite(idx, path, configs, out)
    summary = json.loads((out / "ablation_ext_summary.json").read_text(encoding="utf-8"))
    assert len(summary["configs"]) == 10
    d1 = summary["configs"]["D1"]
    assert d1["group_visual_shots"] and not summary["configs"]["C1"]["group_visual_shots"]
    assert d1["pair_results"] == {"P01": None}
    assert d1["p95_latency_s"] == max(json.loads((out / "D1_latency_s.json").read_text()))
    assert json.loads((out / "D1.jsonl").read_text(encoding="utf-8"))["label"]["qid"] == "PUB01"
    assert not (out / "ablation_dev_summary.md").exists()
    assert not list(out.glob("Lanchay*"))

    plain_out = tmp_path / "ext-plain"
    run_ext_ablation_suite(
        idx, path, configs, plain_out, no_diacritics=True, disable_restoration=True,
        disable_visual_grouping=True,
    )
    plain = json.loads((plain_out / "D1.jsonl").read_text(encoding="utf-8"))
    assert plain["label"] == {**json.loads(path.read_text(encoding="utf-8")), "query": "mo hop roi lay but"}
    assert plain["result"]["clauses"] == ["mo hop", "lay but"]
    assert plain["result"]["diacritics_status"] == "disabled"
    derived = json.loads((plain_out / "ablation_ext_summary.json").read_text(encoding="utf-8"))
    assert derived["source_labels_sha256"] == summary["labels_sha256"]
    assert derived["labels_sha256"] != derived["source_labels_sha256"]
    assert derived["configs"]["D1"]["diacritics_status"] == {"disabled": 1}
    assert derived["disable_visual_grouping"] and not derived["configs"]["D1"]["group_visual_shots"]
    assert json.loads(path.read_text(encoding="utf-8"))["query"] == label.query
