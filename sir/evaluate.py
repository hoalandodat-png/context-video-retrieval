"""Chấm điểm kết quả tìm kiếm đoạn video (`VR@5`, `R@1/R@5` theo `tIoU`, `Order@1`, báo nhầm, từ chối nhầm và độ trễ `p95`).

Chỉ mô-đun này đọc `labels/*.jsonl`; luồng lập chỉ mục bị chặn truy cập thư mục nhãn.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Callable

from sir.contracts import ExperimentConfig, GroundTruthSpan, QueryLabel, SearchResponse
from sir.search import compute_tiou, search_index
from sir.storage import IndexStore


ABLATION_CONFIG_IDS = ("A1", "A2", "A3", "B1", "B2", "B3", "B4", "C1", "C2", "D1")


@dataclass(frozen=True)
class PerQueryScore:
    qid: str
    kind: str
    pair_id: str | None
    status: str
    diagnostic_reason: str
    vr_at_5: int | None          # None cho câu âm
    r1_05: int | None            # None cho câu âm
    r5_05: int | None            # None cho câu âm
    r1_07: int | None            # None cho câu âm
    r5_07: int | None            # None cho câu âm
    order_at_1: int | None       # Chỉ nhận 0/1 cho kind == 'order'; None cho 45 câu dương khác & 12 câu âm!
    false_alarm: int | None      # Chỉ nhận 0/1 cho kind == 'none'
    false_rejection: int | None  # Chỉ nhận 0/1 cho câu dương
    top1_vid: str
    top1_start_ms: int | None
    top1_end_ms: int | None
    anchors_ms: list[int]
    elapsed_ms: float


@dataclass(frozen=True)
class AggregateReport:
    config_id: str
    split: str
    total_queries: int
    positive_queries: int
    negative_queries: int
    order_queries: int
    vr5_hits: int
    r1_05_hits: int
    r5_05_hits: int
    r1_07_hits: int
    r5_07_hits: int
    order1_hits: int
    false_alarms: int
    false_rejections: int
    pair_results: dict[str, bool | None]
    p95_latency_s: float | None = None


def load_labels_jsonl(path: str | Path) -> list[QueryLabel]:
    labels: list[QueryLabel] = []
    seen_qids: set[str] = set()
    for line_no, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        item = QueryLabel.model_validate(json.loads(stripped))
        if item.qid in seen_qids:
            raise ValueError(f"Trùng mã câu hỏi {item.qid} tại dòng {line_no}")
        seen_qids.add(item.qid)
        labels.append(item)
    return labels


def _hit_matches_any_answer(
    vid: str, start_ms: int, end_ms: int, answers: list[GroundTruthSpan], threshold: float
) -> bool:
    for ans in answers:
        if ans.vid == vid and compute_tiou(start_ms, end_ms, ans.start_ms, ans.end_ms) >= threshold:
            return True
    return False


def check_order_at_1(
    vid: str,
    start_ms: int,
    end_ms: int,
    anchors_ms: list[int],
    answers: list[GroundTruthSpan],
    tiou_threshold: float = 0.5,
) -> bool:
    """Kiểm tra tiêu chí `Order@1` nghiêm ngặt trên khoảng nửa mở `[start_ms, end_ms)`."""
    if start_ms >= end_ms or len(anchors_ms) < 2:
        return False

    for ans in answers:
        if ans.vid != vid or len(ans.events_ms) < 2:
            continue
        if compute_tiou(start_ms, end_ms, ans.start_ms, ans.end_ms) < tiou_threshold:
            continue

        k_req = len(ans.events_ms)
        if len(anchors_ms) < k_req:
            continue
        used_anchors = anchors_ms[:k_req]

        # Bất biến `start_ms <= a_1 < a_2 < ... < a_k < end_ms` (biên cuối `end_ms` là loại trừ!)
        if not (start_ms <= used_anchors[0] and used_anchors[-1] < end_ms):
            continue
        if any(used_anchors[i] >= used_anchors[i + 1] for i in range(k_req - 1)):
            continue

        # Từng mốc neo phải rơi vào đúng khoảng sự kiện tương ứng `[ev_s, ev_e)` của CÙNG đáp án `ans`
        if all(
            ev_s <= a_val < ev_e
            for a_val, (ev_s, ev_e) in zip(used_anchors, ans.events_ms)
        ):
            return True

    return False


def score_single_query(label: QueryLabel, resp: SearchResponse) -> PerQueryScore:
    """Chấm điểm 1 phản hồi `SearchResponse` đối chiếu với `QueryLabel`."""
    top1 = resp.hits[0] if (resp.status == "ok" and resp.hits) else None

    if label.kind == "none":
        fa = 1 if resp.status == "ok" and len(resp.hits) > 0 else 0
        return PerQueryScore(
            qid=label.qid,
            kind=label.kind,
            pair_id=label.pair_id,
            status=resp.status,
            diagnostic_reason=resp.diagnostic_reason,
            vr_at_5=None,
            r1_05=None,
            r5_05=None,
            r1_07=None,
            r5_07=None,
            order_at_1=None,
            false_alarm=fa,
            false_rejection=None,
            top1_vid=top1.vid if top1 else "",
            top1_start_ms=top1.start_ms if top1 else None,
            top1_end_ms=top1.end_ms if top1 else None,
            anchors_ms=top1.anchors_ms if top1 else [],
            elapsed_ms=resp.elapsed_ms,
        )

    # Câu dương: `VR@5` tính trên 5 video phân biệt đầu tiên TRƯỚC cổng cắt biên và từ chối
    gt_vids = {ans.vid for ans in label.answers}
    pre_vids = resp.pre_gate_top_videos[:5]
    if not pre_vids and resp.hits:
        seen_v: list[str] = []
        for h in resp.hits:
            if h.vid not in seen_v:
                seen_v.append(h.vid)
            if len(seen_v) == 5:
                break
        pre_vids = seen_v
    vr5 = 1 if any(v in gt_vids for v in pre_vids) else 0

    if resp.status == "no_match" or not resp.hits:
        return PerQueryScore(
            qid=label.qid,
            kind=label.kind,
            pair_id=label.pair_id,
            status="no_match",
            diagnostic_reason=resp.diagnostic_reason,
            vr_at_5=vr5,
            r1_05=0,
            r5_05=0,
            r1_07=0,
            r5_07=0,
            order_at_1=0 if label.kind == "order" else None,
            false_alarm=None,
            false_rejection=1,
            top1_vid="",
            top1_start_ms=None,
            top1_end_ms=None,
            anchors_ms=[],
            elapsed_ms=resp.elapsed_ms,
        )

    hits5 = resp.hits[:5]
    h1 = hits5[0]
    r1_05 = 1 if _hit_matches_any_answer(h1.vid, h1.start_ms, h1.end_ms, label.answers, 0.5) else 0
    r5_05 = (
        1
        if any(_hit_matches_any_answer(h.vid, h.start_ms, h.end_ms, label.answers, 0.5) for h in hits5)
        else 0
    )
    r1_07 = 1 if _hit_matches_any_answer(h1.vid, h1.start_ms, h1.end_ms, label.answers, 0.7) else 0
    r5_07 = (
        1
        if any(_hit_matches_any_answer(h.vid, h.start_ms, h.end_ms, label.answers, 0.7) for h in hits5)
        else 0
    )

    ord1: int | None = None
    if label.kind == "order":
        ord1 = (
            1
            if check_order_at_1(h1.vid, h1.start_ms, h1.end_ms, h1.anchors_ms, label.answers, 0.5)
            else 0
        )

    return PerQueryScore(
        qid=label.qid,
        kind=label.kind,
        pair_id=label.pair_id,
        status="ok",
        diagnostic_reason=resp.diagnostic_reason,
        vr_at_5=vr5,
        r1_05=r1_05,
        r5_05=r5_05,
        r1_07=r1_07,
        r5_07=r5_07,
        order_at_1=ord1,
        false_alarm=None,
        false_rejection=0,
        top1_vid=h1.vid,
        top1_start_ms=h1.start_ms,
        top1_end_ms=h1.end_ms,
        anchors_ms=h1.anchors_ms,
        elapsed_ms=resp.elapsed_ms,
    )


def aggregate_scores(
    config_id: str,
    split: str,
    scores: list[PerQueryScore],
    p95_latency_s: float | None = None,
) -> AggregateReport:
    pos = [s for s in scores if s.kind != "none"]
    neg = [s for s in scores if s.kind == "none"]
    ords = [s for s in scores if s.kind == "order"]

    # Kiểm tra các cặp chẩn đoán đảo hành động (P01, P02, P03): câu thuận Order@1 == 1 VÀ câu đảo False Alarm == 0
    by_pair: dict[str, list[PerQueryScore]] = {}
    for s in scores:
        if s.pair_id:
            by_pair.setdefault(s.pair_id, []).append(s)

    pair_results: dict[str, bool | None] = {}
    for pid, items in sorted(by_pair.items()):
        pos_items = [x for x in items if x.kind == "order"]
        neg_items = [x for x in items if x.kind == "none"]
        # Một câu thuận đứng riêng vẫn chấm Order@1, chưa đủ để kết luận về cặp.
        if not pos_items or not neg_items:
            pair_results[pid] = None
        else:
            pair_results[pid] = all(x.order_at_1 == 1 for x in pos_items) and all(
                x.false_alarm == 0 for x in neg_items
            )

    report = AggregateReport(
        config_id=config_id,
        split=split,
        total_queries=len(scores),
        positive_queries=len(pos),
        negative_queries=len(neg),
        order_queries=len(ords),
        vr5_hits=sum(s.vr_at_5 or 0 for s in pos),
        r1_05_hits=sum(s.r1_05 or 0 for s in pos),
        r5_05_hits=sum(s.r5_05 or 0 for s in pos),
        r1_07_hits=sum(s.r1_07 or 0 for s in pos),
        r5_07_hits=sum(s.r5_07 or 0 for s in pos),
        order1_hits=sum(s.order_at_1 or 0 for s in ords),
        false_alarms=sum(s.false_alarm or 0 for s in neg),
        false_rejections=sum(s.false_rejection or 0 for s in pos),
        pair_results=pair_results,
        p95_latency_s=p95_latency_s,
    )

    # Kiểm định bất biến toán học giống cổng chặn gian lận trên sheet `Nghiệm thu`
    assert report.r1_05_hits <= report.r5_05_hits, "Vi phạm R@1@0.5 <= R@5@0.5"
    assert report.r1_07_hits <= report.r5_07_hits, "Vi phạm R@1@0.7 <= R@5@0.7"
    assert report.r1_07_hits <= report.r1_05_hits, "Vi phạm R@1@0.7 <= R@1@0.5"
    assert report.r5_07_hits <= report.r5_05_hits, "Vi phạm R@5@0.7 <= R@5@0.5"
    assert report.order1_hits <= report.r1_05_hits, "Vi phạm Order@1 <= R@1@0.5"
    assert (
        report.r5_05_hits + report.false_rejections <= report.positive_queries
    ), "Vi phạm R@5@0.5 + Từ chối nhầm <= Tổng câu dương"
    return report


def measure_p95_latency_seconds(
    queries: list[str],
    run_fn: Callable[[str], object],
    *,
    warmup_runs: int = 5,
    rounds: int = 3,
    seed: int = 2026,
) -> tuple[float, list[float]]:
    """Đo độ trễ `p95` bằng `time.perf_counter()` sau `warmup_runs` lượt làm nóng và `rounds` vòng xáo trộn."""
    if not queries:
        raise ValueError("Danh sách câu đo độ trễ không được rỗng")

    for i in range(warmup_runs):
        run_fn(queries[i % len(queries)])

    rng = random.Random(seed)
    durations_s: list[float] = []
    for _ in range(rounds):
        batch = list(queries)
        rng.shuffle(batch)
        for q in batch:
            t0 = time.perf_counter()
            run_fn(q)
            dt = time.perf_counter() - t0
            durations_s.append(dt)

    durations_s.sort()
    n = len(durations_s)
    # Với N = 216: ceil(0.95 * 216) = 206 -> chỉ số 0-based là 205 (đúng phần tử thứ 206 theo quy ước Excel!)
    idx_1based = max(1, min(n, math.ceil(0.95 * n)))
    return durations_s[idx_1based - 1], durations_s


def export_excel_tsv(scores: list[PerQueryScore], out_tsv: Path) -> None:
    """Xuất tệp TSV theo đúng quy tắc của sheet `Lần chạy`:
    Cột `order_at_1` ĐỂ TRỐNG hoàn toàn cho 45 câu dương không thuộc nhóm `order` và 12 câu âm!
    """
    header = [
        "qid",
        "kind",
        "status",
        "vr_at_5",
        "r1_05",
        "r5_05",
        "r1_07",
        "r5_07",
        "order_at_1",
        "false_alarm",
        "false_rejection",
        "top1_vid",
        "top1_start_ms",
        "top1_end_ms",
        "elapsed_ms",
    ]
    lines = ["\t".join(header)]
    for s in scores:
        row = [
            s.qid,
            s.kind,
            s.status,
            "" if s.vr_at_5 is None else str(s.vr_at_5),
            "" if s.r1_05 is None else str(s.r1_05),
            "" if s.r5_05 is None else str(s.r5_05),
            "" if s.r1_07 is None else str(s.r1_07),
            "" if s.r5_07 is None else str(s.r5_07),
            "" if s.order_at_1 is None else str(s.order_at_1),
            "" if s.false_alarm is None else str(s.false_alarm),
            "" if s.false_rejection is None else str(s.false_rejection),
            s.top1_vid,
            "" if s.top1_start_ms is None else str(s.top1_start_ms),
            "" if s.top1_end_ms is None else str(s.top1_end_ms),
            f"{s.elapsed_ms:.3f}",
        ]
        lines.append("\t".join(row))
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm độc lập tập Dev / Test / Ext")
    parser.add_argument("--index", required=True, help="Đường dẫn thư mục chỉ mục (vd: index/test-v1)")
    parser.add_argument("--labels", required=True, help="Đường dẫn tệp nhãn JSONL (vd: labels/test.jsonl)")
    parser.add_argument("--config", required=True, help="Tệp cấu hình YAML (vd: configs/D1.yaml)")
    parser.add_argument("--out", required=True, help="Tệp xuất chi tiết JSONL (vd: runs/D1_test.jsonl)")
    parser.add_argument("--measure-p95", action="store_true", help="Chạy đủ 3 vòng đo p95 perf_counter")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    store = IndexStore.open(args.index, verify_hashes=True)
    labels = load_labels_jsonl(args.labels)

    from sir.encoders import DeterministicBagEncoder, Siglip2Encoder, VietnameseTextEncoder

    if str(store.manifest.get("encoder_id", "")).startswith("mock/"):
        img_enc = DeterministicBagEncoder(dim=store.dim, encoder_id=store.manifest["encoder_id"])
    else:
        img_enc = Siglip2Encoder(model_id=store.manifest["encoder_id"])

    txt_enc = None
    if cfg.enable_hybrid_asr and store.manifest.get("text_encoder_id"):
        tid = str(store.manifest["text_encoder_id"])
        if tid.startswith("mock/"):
            txt_enc = DeterministicBagEncoder(dim=int(store.manifest["text_dim"]), encoder_id=tid)
        else:
            txt_enc = VietnameseTextEncoder(model_id=tid)

    scores: list[PerQueryScore] = []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f_out:
        for lbl in labels:
            resp = search_index(
                store, lbl.query, cfg, image_encoder=img_enc, text_encoder=txt_enc, k=5
            )
            sc = score_single_query(lbl, resp)
            scores.append(sc)
            f_out.write(json.dumps(sc.__dict__, ensure_ascii=False) + "\n")

    p95_s: float | None = None
    if args.measure_p95:
        p95_s, _ = measure_p95_latency_seconds(
            [lbl.query for lbl in labels],
            lambda q: search_index(store, q, cfg, image_encoder=img_enc, text_encoder=txt_enc, k=5),
        )

    tsv_path = out_path.with_suffix(".tsv")
    export_excel_tsv(scores, tsv_path)
    agg = aggregate_scores(cfg.config_id, store.manifest["split"], scores, p95_latency_s=p95_s)
    print(json.dumps(agg.__dict__, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
