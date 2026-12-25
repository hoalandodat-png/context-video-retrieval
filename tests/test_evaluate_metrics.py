"""Kiểm thử độc lập bộ chấm `sir.evaluate` (tIoU, Order@1 biên loại trừ, P01-P03, p95 và TSV Excel)."""

from pathlib import Path

from sir.contracts import GroundTruthSpan, QueryLabel, SearchHit, SearchResponse
from sir.evaluate import (
    aggregate_scores,
    check_order_at_1,
    export_excel_tsv,
    measure_p95_latency_seconds,
    score_single_query,
)
from sir.search import compute_tiou


def test_tiou_half_open_boundary() -> None:
    # [02:14, 02:26) = [134000, 146000) vs [02:16, 02:30) = [136000, 150000) -> 10/16 = 0.625
    val = compute_tiou(134_000, 146_000, 136_000, 150_000)
    assert abs(val - 0.625) < 1e-9
    # Hai khoảng chạm nhau tại biên nửa mở [0, 10000) và [10000, 20000) có giao bằng 0
    assert compute_tiou(0, 10_000, 10_000, 20_000) == 0.0


def test_order_at_1_strict_boundary_and_same_answer_rules() -> None:
    # V01: mở sổ [34s, 38s) rồi kẹp giấy [41s, 46s)
    gt = [
        GroundTruthSpan(
            vid="V01",
            start_ms=34_000,
            end_ms=46_000,
            events_ms=[(34_000, 38_000), (41_000, 46_000)],
        ),
        GroundTruthSpan(
            vid="V01",
            start_ms=90_000,
            end_ms=102_000,
            events_ms=[(90_000, 94_000), (97_000, 102_000)],
        ),
    ]
    # Neo đúng (35s, 42s) -> ĐẠT
    assert check_order_at_1("V01", 34_000, 46_000, [35_000, 42_000], gt) is True
    # Đảo ngược (42s, 35s) -> TRƯỢT
    assert check_order_at_1("V01", 34_000, 46_000, [42_000, 35_000], gt) is False
    # Biên cuối loại trừ: 38.000 ms không thuộc [34.000, 38.000) -> TRƯỢT
    assert check_order_at_1("V01", 34_000, 46_000, [38_000, 42_000], gt) is False
    # Trộn neo giữa 2 đáp án khác nhau (35s của đáp án 1 và 98s của đáp án 2) -> TRƯỢT
    assert check_order_at_1("V01", 34_000, 102_000, [35_000, 98_000], gt) is False


def test_reversal_pair_p01_invariants_and_excel_tsv_export(tmp_path: Path) -> None:
    lbl_pos = QueryLabel(
        qid="T001",
        split="test",
        kind="order",
        query="Mở sổ xanh rồi kẹp tờ giấy vàng",
        pair_id="P01",
        answers=[
            GroundTruthSpan(
                vid="V01",
                start_ms=34_000,
                end_ms=46_000,
                events_ms=[(34_000, 38_000), (41_000, 46_000)],
            )
        ],
    )
    lbl_img = QueryLabel(
        qid="T002",
        split="test",
        kind="image",
        query="Cảnh bàn học có sổ xanh",
        answers=[GroundTruthSpan(vid="V01", start_ms=32_000, end_ms=40_000)],
    )
    lbl_neg = QueryLabel(
        qid="T062",
        split="test",
        kind="none",
        query="Kẹp tờ giấy vàng trước khi mở sổ xanh",
        pair_id="P01",
        answers=[],
    )

    resp_pos = SearchResponse(
        status="ok",
        index="test-v1",
        config_id="D1",
        elapsed_ms=12.4,
        pre_gate_top_videos=["V01"],
        hits=[
            SearchHit(
                vid="V01",
                start_ms=34_000,
                end_ms=46_000,
                rank=1,
                score=0.045,
                anchors_ms=[35_000, 42_000],
            )
        ],
    )
    # Câu dương bị từ chối nhầm nhưng video đích vẫn nằm trong pre_gate_top_videos -> VR@5 = 1, R@K = 0
    resp_false_rej = SearchResponse(
        status="no_match",
        index="test-v1",
        config_id="D1",
        elapsed_ms=9.1,
        pre_gate_top_videos=["V02", "V01"],
        diagnostic_reason="low_primary_score",
        hits=[],
    )
    resp_neg = SearchResponse(
        status="no_match",
        index="test-v1",
        config_id="D1",
        elapsed_ms=8.5,
        pre_gate_top_videos=["V01"],
        diagnostic_reason="excluded_by_ordering",
        hits=[],
    )

    scores = [
        score_single_query(lbl_pos, resp_pos),
        score_single_query(lbl_img, resp_false_rej),
        score_single_query(lbl_neg, resp_neg),
    ]
    agg = aggregate_scores("D1", "test", scores)
    assert agg.vr5_hits == 2
    assert agg.r1_05_hits == 1
    assert agg.order1_hits == 1
    assert agg.false_rejections == 1
    assert agg.false_alarms == 0
    assert agg.pair_results["P01"] is True

    tsv_file = tmp_path / "D1_test.tsv"
    export_excel_tsv(scores, tsv_file)
    rows = [line.split("\t") for line in tsv_file.read_text(encoding="utf-8").strip().splitlines()]
    # Dòng T001 (order) có cột order_at_1 (index 8) == '1'; dòng T002 (image) và T062 (none) bắt buộc ĐỂ TRỐNG ''!
    assert rows[1][8] == "1"
    assert rows[2][8] == ""
    assert rows[3][8] == ""


def test_p95_latency_216_runs_picks_206th_element() -> None:
    queries = [f"câu truy vấn số {i}" for i in range(72)]
    p95_s, samples = measure_p95_latency_seconds(queries, lambda q: len(q), warmup_runs=5, rounds=3)
    assert len(samples) == 216
    assert p95_s == samples[205]  # Phần tử thứ 206 (1-based)
