"""Trình chạy thí nghiệm Ablation Dev, khảo sát ngoài miền Ext và chấm khóa Test.

Đặc biệt: Ở chế độ `--locked-test`, xuất chính xác 3 khối TSV khớp từng ô màu vàng của sheet `Lần chạy`
trong `Theo-doi-Scene-Intelligence-Retrieval.xlsx` (không chạm vào các cột công thức `L`, `P`, `W`):
1. `Lanchay_C7_K78_status.tsv`  -> Dán vào `Lần chạy!C7:K78`
2. `Lanchay_M7_O78_latency.tsv` -> Dán vào `Lần chạy!M7:O78` (3 vòng độ trễ D1 tính bằng giây)
3. `Lanchay_Q7_V66_metrics.tsv` -> Dán vào `Lần chạy!Q7:V66` (`VR@5, R@5@0.5, R@1@0.5, R@5@0.7, R@1@0.7, Order@1`)
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.contracts import ExperimentConfig
from sir.diacritics import MODEL_ID, REVISION
from sir.encoders import DeterministicBagEncoder, Siglip2Encoder, VietnameseTextEncoder
from sir.evaluate import (
    ABLATION_CONFIG_IDS, PerQueryScore, aggregate_scores, load_labels_jsonl,
    measure_p95_latency_seconds, score_single_query,
)
from sir.search import search_index
from sir.storage import IndexStore, sha256_file
from sir.vietnamese import fold_vietnamese_ascii


def _load_encoders(store: IndexStore):
    enc_id = str(store.manifest["encoder_id"])
    if enc_id.startswith("mock/"):
        img_enc = DeterministicBagEncoder(dim=store.dim, encoder_id=enc_id)
    else:
        img_enc = Siglip2Encoder(model_id=enc_id)

    txt_enc = None
    if store.manifest.get("text_encoder_id"):
        tid = str(store.manifest["text_encoder_id"])
        if tid.startswith("mock/"):
            txt_enc = DeterministicBagEncoder(dim=int(store.manifest.get("text_dim", 64)), encoder_id=tid)
        else:
            txt_enc = VietnameseTextEncoder(model_id=tid)
    return img_enc, txt_enc


def run_dev_ablation_suite(index_dir: Path, labels_path: Path, configs_dir: Path, out_dir: Path) -> str:
    return _run_ablation_suite(index_dir, labels_path, configs_dir, out_dir, external=False)


def run_ext_ablation_suite(
    index_dir: Path, labels_path: Path, configs_dir: Path, out_dir: Path, *,
    no_diacritics: bool = False, disable_restoration: bool = False,
    disable_visual_grouping: bool = False,
) -> str:
    """Lưu điểm từng câu, kết quả tìm kiếm và độ trễ riêng cho dữ liệu ngoài miền."""
    return _run_ablation_suite(
        index_dir, labels_path, configs_dir, out_dir, external=True,
        no_diacritics=no_diacritics, disable_restoration=disable_restoration,
        disable_visual_grouping=disable_visual_grouping,
    )


def _run_ablation_suite(
    index_dir: Path, labels_path: Path, configs_dir: Path, out_dir: Path, *, external: bool,
    no_diacritics: bool = False, disable_restoration: bool = False,
    disable_visual_grouping: bool = False,
) -> str:
    store = IndexStore.open(index_dir, verify_hashes=True)
    try:
        labels = load_labels_jsonl(labels_path)
        if external:
            if store.manifest["split"] != "ext" or not labels or any(l.split != "ext" for l in labels):
                raise ValueError("Chế độ ext-ablation chỉ nhận chỉ mục và nhãn ngoài miền (split=ext).")
            for label in labels:
                for answer in label.answers:
                    video = store.videos.get(answer.vid)
                    if not video or answer.end_ms > video.duration_ms:
                        raise ValueError(f"{label.qid} có đáp án ngoài chỉ mục hoặc quá thời lượng video.")
        source_path = labels_path
        out_dir.mkdir(parents=True, exist_ok=True)
        if no_diacritics:
            labels_path = out_dir / "queries_no_diacritics.jsonl"
            if labels_path.resolve() == source_path.resolve():
                raise ValueError("Tệp biến thể trùng với tệp nhãn gốc.")
            labels = [
                lbl.model_copy(update={"query": fold_vietnamese_ascii(lbl.query)}) for lbl in labels
            ]
            labels_path.write_text("".join(lbl.model_dump_json() + "\n" for lbl in labels), encoding="utf-8")
        img_enc, txt_enc = _load_encoders(store)

        md_lines = [
            "| Cấu hình | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        reports = {}
        for cfg_id in ABLATION_CONFIG_IDS:
            yml = configs_dir / f"{cfg_id}.yaml"
            if not yml.is_file() and not external:
                continue
            cfg = ExperimentConfig.from_yaml(yml)
            if disable_restoration:
                cfg = cfg.model_copy(update={"restore_diacritics": False})
            if disable_visual_grouping:
                cfg = cfg.model_copy(update={"group_visual_shots": False})
            if cfg.config_id != cfg_id:
                raise ValueError(f"Mã cấu hình {cfg.config_id} không khớp {yml.name}")
            if external and cfg.use_learned_reranker and not Path(cfg.reranker_path).is_file():
                raise FileNotFoundError(cfg.reranker_path)

            def retrieve(query: str):
                return search_index(store, query, cfg, image_encoder=img_enc, text_encoder=txt_enc, k=5)

            scores = []
            details = []
            restoration_counts = Counter()
            for lbl in labels:
                response = retrieve(lbl.query)
                restoration_counts[response.diacritics_status] += 1
                score = score_single_query(lbl, response)
                scores.append(score)
                if external:
                    details.append(json.dumps({
                        "label": lbl.model_dump(), "result": response.model_dump(), "score": asdict(score)
                    }, ensure_ascii=False))
            p95_s = None
            if external:
                (out_dir / f"{cfg_id}.jsonl").write_text("\n".join(details) + "\n", encoding="utf-8")
                if cfg_id == "D1":
                    p95_s, durations = measure_p95_latency_seconds([l.query for l in labels], retrieve)
                    (out_dir / "D1_latency_s.json").write_text(json.dumps(durations), encoding="utf-8")
            agg = aggregate_scores(cfg_id, store.manifest["split"], scores, p95_latency_s=p95_s)
            if external:
                reports[cfg_id] = {
                    **asdict(agg), "config_sha256": sha256_file(yml),
                    "reranker_sha256": sha256_file(Path(cfg.reranker_path)) if cfg.use_learned_reranker else None,
                    "restore_diacritics": cfg.restore_diacritics,
                    "group_visual_shots": cfg.group_visual_shots,
                    "diacritics_status": dict(restoration_counts),
                }
            pos_n, ord_n, neg_n = agg.positive_queries, agg.order_queries, agg.negative_queries
            md_lines.append(
                f"| **{cfg_id}** | {agg.vr5_hits}/{pos_n} | {agg.r5_05_hits}/{pos_n} | "
                f"{agg.r1_05_hits}/{pos_n} | {agg.r5_07_hits}/{pos_n} | {agg.r1_07_hits}/{pos_n} | "
                f"{agg.order1_hits}/{ord_n} | {agg.false_alarms}/{neg_n} | {agg.false_rejections}/{pos_n} |"
            )

        name = "ablation_dev_summary"
        if external:
            name = "ablation_ext_summary"
            md_lines[:0] = [
                f"# Khảo sát ngoài miền trên `{store.version}`",
                "",
                f"Bộ `{labels_path.name}` gồm {len(labels)} truy vấn trên {len(store.videos)} video. "
                "Kết quả được báo cáo riêng với tập Test nghiệm thu.",
                "",
            ]
            md_lines += [
                "",
                f"D1 xử lý dấu theo từng câu `{reports['D1']['diacritics_status']}`.",
                f"D1 {'bật' if reports['D1']['group_visual_shots'] else 'tắt'} ghép cảnh liên tiếp.",
                "",
                f"Độ trễ p95 của D1 là **{reports['D1']['p95_latency_s'] * 1000:.1f} ms** "
                f"trên {3 * len(labels)} lượt đo sau 5 lượt làm nóng. Chỉ đo hàm tìm kiếm cục bộ.",
                "",
                "Các tệp `A1.jsonl` đến `D1.jsonl` lưu truy vấn, nhãn, kết quả và điểm từng câu. "
                "Trong `pair_results`, `null` nghĩa là thiếu câu thuận hoặc câu đảo.",
            ]
            report = {
                "index": store.version, "manifest_sha256": sha256_file(index_dir / "manifest.json"),
                "labels_sha256": sha256_file(labels_path),
                "source_labels_sha256": sha256_file(source_path),
                "query_variant": "no_diacritics" if no_diacritics else "original",
                "restoration_model": {"id": MODEL_ID, "revision": REVISION},
                "disable_restoration": disable_restoration,
                "disable_visual_grouping": disable_visual_grouping,
                "code_sha256": {
                    f: sha256_file(Path(__file__).resolve().parents[1] / f)
                    for f in ("sir/search.py", "sir/vietnamese.py", "sir/evaluate.py", "sir/contracts.py",
                              "sir/encoders.py", "sir/diacritics.py", "sir/storage.py", "sir/visual_scenes.py",
                              "sir/reranker.py", "scripts/run_experiments.py")
                },
                "configs": reports,
            }
            (out_dir / f"{name}.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        table_md = "\n".join(md_lines)
        (out_dir / f"{name}.md").write_text(table_md + "\n", encoding="utf-8")
        return table_md
    finally:
        store.close()


def run_locked_test_for_excel(
    index_dir: Path,
    labels_path: Path,
    configs_dir: Path,
    out_dir: Path,
    *,
    run_id_a1: str = "RUN-A1-TEST-V1",
    run_id_b1: str = "RUN-B1-TEST-V1",
    run_id_d1: str = "RUN-D1-TEST-V1",
) -> dict[str, object]:
    """Chạy chấm Test 1 lần cho `A1, B1, D1` + 3 vòng xáo trộn đo 216 lượt `perf_counter` và xuất 3 tệp TSV Excel."""
    store = IndexStore.open(index_dir, verify_hashes=True)
    try:
        labels = load_labels_jsonl(labels_path)
        img_enc, txt_enc = _load_encoders(store)
        out_dir.mkdir(parents=True, exist_ok=True)

        cfg_a1 = ExperimentConfig.from_yaml(configs_dir / "A1.yaml")
        cfg_b1 = ExperimentConfig.from_yaml(configs_dir / "B1.yaml")
        cfg_d1 = ExperimentConfig.from_yaml(configs_dir / "D1.yaml")

        scores_a1: dict[str, PerQueryScore] = {}
        scores_b1: dict[str, PerQueryScore] = {}
        scores_d1: dict[str, PerQueryScore] = {}

        for lbl in labels:
            scores_a1[lbl.qid] = score_single_query(
                lbl, search_index(store, lbl.query, cfg_a1, image_encoder=img_enc, text_encoder=txt_enc, k=5)
            )
            scores_b1[lbl.qid] = score_single_query(
                lbl, search_index(store, lbl.query, cfg_b1, image_encoder=img_enc, text_encoder=txt_enc, k=5)
            )
            scores_d1[lbl.qid] = score_single_query(
                lbl, search_index(store, lbl.query, cfg_d1, image_encoder=img_enc, text_encoder=txt_enc, k=5)
            )

        # 5 lượt làm nóng riêng rồi đo 3 vòng xáo trộn thứ tự câu hỏi bằng time.perf_counter() (đơn vị: giây)
        for i in range(5):
            search_index(
                store, labels[i % len(labels)].query, cfg_d1, image_encoder=img_enc, text_encoder=txt_enc, k=5
            )

        rng = random.Random(20261228)
        per_qid_rounds_s: dict[str, list[float]] = {lbl.qid: [] for lbl in labels}
        all_latencies_s: list[float] = []
        for _ in range(3):
            shuffled = list(labels)
            rng.shuffle(shuffled)
            for lbl in shuffled:
                t0 = time.perf_counter()
                search_index(store, lbl.query, cfg_d1, image_encoder=img_enc, text_encoder=txt_enc, k=5)
                dt_s = max(0.0001, time.perf_counter() - t0)
                per_qid_rounds_s[lbl.qid].append(dt_s)
                all_latencies_s.append(dt_s)

        all_latencies_s.sort()
        idx_206 = min(len(all_latencies_s) - 1, max(0, int(__import__("math").ceil(0.95 * len(all_latencies_s))) - 1))
        p95_s = all_latencies_s[idx_206]

        # Khối 1: C7:K78 (Câu A1, Trạng thái A1, Mã chạy A1, Câu B1, Trạng thái B1, Mã chạy B1, Câu D1, Trạng thái D1, Mã chạy D1)
        b1_lines = [
            "\t".join(
                [
                    lbl.qid, scores_a1[lbl.qid].status, run_id_a1,
                    lbl.qid, scores_b1[lbl.qid].status, run_id_b1,
                    lbl.qid, scores_d1[lbl.qid].status, run_id_d1,
                ]
            )
            for lbl in labels
        ]
        (out_dir / "Lanchay_C7_K78_status.tsv").write_text("\n".join(b1_lines) + "\n", encoding="utf-8")

        # Khối 2: M7:O78 (D1 lần 1, D1 lần 2, D1 lần 3 — đơn vị giây)
        b2_lines = [
            "\t".join(f"{val:.6f}" for val in per_qid_rounds_s[lbl.qid])
            for lbl in labels
        ]
        (out_dir / "Lanchay_M7_O78_latency.tsv").write_text("\n".join(b2_lines) + "\n", encoding="utf-8")

        # Khối 3: Q7:V66 (Chỉ xuất các câu dương: VR@5, R@5>=0.5, R@1>=0.5, R@5>=0.7, R@1>=0.7, Order@1)
        b3_lines: list[str] = []
        for lbl in labels:
            if lbl.kind == "none":
                continue
            s = scores_d1[lbl.qid]
            ord_cell = "" if s.order_at_1 is None else str(s.order_at_1)
            b3_lines.append(
                "\t".join(
                    [
                        str(s.vr_at_5 or 0),
                        str(s.r5_05 or 0),
                        str(s.r1_05 or 0),
                        str(s.r5_07 or 0),
                        str(s.r1_07 or 0),
                        ord_cell,
                    ]
                )
            )
        (out_dir / "Lanchay_Q7_V66_metrics.tsv").write_text("\n".join(b3_lines) + "\n", encoding="utf-8")

        agg_d1 = aggregate_scores("D1", store.manifest["split"], list(scores_d1.values()), p95_latency_s=p95_s)
        summary = agg_d1.__dict__
        (out_dir / "locked_test_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Ablation Dev, khảo sát Ext hoặc chấm khóa Test xuất TSV Excel")
    parser.add_argument("--mode", choices=["dev-ablation", "ext-ablation", "locked-test"], required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--configs-dir", default="configs")
    parser.add_argument("--out-dir", default="runs")
    parser.add_argument("--no-diacritics", action="store_true", help="Ext, bỏ dấu và viết thường toàn bộ câu hỏi")
    parser.add_argument("--disable-restoration", action="store_true", help="Ext, tắt mô hình thêm dấu khi đo")
    parser.add_argument("--disable-visual-grouping", action="store_true", help="Ext, tắt ghép cảnh liên tiếp")
    args = parser.parse_args()

    if (args.no_diacritics or args.disable_restoration or args.disable_visual_grouping) and args.mode != "ext-ablation":
        parser.error("Chỉ dùng biến thể truy vấn với --mode ext-ablation")
    if args.mode == "ext-ablation":
        print(run_ext_ablation_suite(
            Path(args.index), Path(args.labels), Path(args.configs_dir), Path(args.out_dir),
            no_diacritics=args.no_diacritics, disable_restoration=args.disable_restoration,
            disable_visual_grouping=args.disable_visual_grouping,
        ))
    elif args.mode == "dev-ablation":
        print(run_dev_ablation_suite(Path(args.index), Path(args.labels), Path(args.configs_dir), Path(args.out_dir)))
    else:
        res = run_locked_test_for_excel(
            Path(args.index), Path(args.labels), Path(args.configs_dir), Path(args.out_dir)
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
