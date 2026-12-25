"""Đo độ bền với biến thể câu truy vấn tiếng Việt và xuất báo cáo phân nhóm ca sai kèm Contact Sheet.

1. Sinh và chấm độc lập 3 bộ biến thể ngôn ngữ trên các câu dương:
   - `no_diacritics`      : Bỏ dấu tiếng Việt (`đ -> d`, tách dấu thanh & mũ).
   - `lexical_paraphrase` : Đổi sang từ đồng nghĩa thông dụng.
   - `syntax_reordering`  : Đảo cấu trúc câu hai hành động (`A rồi B` -> `B sau khi A`, `Trước khi B, thì A`).
2. Trích tối đa 10 ca sai, phân vào 5 nhóm lỗi (`missed_video`, `wrong_boundary`, `wrong_order`,
   `missing_ocr_asr`, `rejection_error`) và xuất ảnh dải phim (`Contact Sheet`) cho từng ca.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.contact_sheet import render_contact_sheet
from sir.contracts import ExperimentConfig, QueryLabel
from sir.encoders import DeterministicBagEncoder, Siglip2Encoder, VietnameseTextEncoder
from sir.evaluate import PerQueryScore, aggregate_scores, load_labels_jsonl, score_single_query
from sir.search import search_index
from sir.storage import IndexStore
from sir.vietnamese import fold_vietnamese_ascii, parse_ordered_clauses


PARAPHRASE_LEXICON: list[tuple[str, str]] = [
    (r"\bsổ\b", "cuốn vở"),
    (r"\bcốc\b", "chiếc ly"),
    (r"\bly\b", "chiếc cốc"),
    (r"\bthanh toán\b", "đóng tiền"),
    (r"\bxe buýt\b", "xe bus"),
    (r"\bba lô\b", "cặp đeo lưng"),
    (r"\bđiện thoại\b", "máy di động"),
    (r"\bmáy tính\b", "chiếc laptop"),
    (r"\btai nghe\b", "headphone"),
]


def build_paraphrase_query(query: str) -> str:
    out = query
    for pat, repl in PARAPHRASE_LEXICON:
        new_out = re.sub(pat, repl, out, count=1, flags=re.IGNORECASE | re.UNICODE)
        if new_out != out:
            out = new_out
            break
    if out == query:
        out = f"Khúc video quay cảnh {query[0].lower() + query[1:]}" if len(query) > 2 else query
    return out


def generate_robustness_suites(labels: list[QueryLabel]) -> dict[str, list[QueryLabel]]:
    """Tạo 3 bộ biến thể ngôn ngữ tách riêng khỏi tập nhãn gốc."""
    pos_labels = [l for l in labels if l.kind != "none"]

    no_diacritics = [
        l.model_copy(update={"qid": f"{l.qid}_NODIA", "query": fold_vietnamese_ascii(l.query)})
        for l in pos_labels
    ]
    paraphrased = [
        l.model_copy(update={"qid": f"{l.qid}_PARA", "query": build_paraphrase_query(l.query)})
        for l in pos_labels
    ]

    reordered: list[QueryLabel] = []
    for l in pos_labels:
        if l.kind == "order":
            clauses = parse_ordered_clauses(l.query)
            if len(clauses) == 2:
                a, b = clauses[0], clauses[1]
                reordered.append(
                    l.model_copy(
                        update={
                            "qid": f"{l.qid}_SAUKHI",
                            "query": f"{b[0].upper() + b[1:]} sau khi {a[0].lower() + a[1:]}",
                        }
                    )
                )
                reordered.append(
                    l.model_copy(
                        update={
                            "qid": f"{l.qid}_TRUOCKHI",
                            "query": f"Trước khi {b[0].lower() + b[1:]}, thì {a[0].lower() + a[1:]}",
                        }
                    )
                )

    return {
        "no_diacritics": no_diacritics,
        "lexical_paraphrase": paraphrased,
        "syntax_reordering": reordered,
    }


def classify_failure_case(lbl: QueryLabel, sc: PerQueryScore) -> str | None:
    """Phân nhóm ca sai vào 5 nhóm nguyên nhân lỗi truy xuất."""
    if lbl.kind == "none":
        return "rejection_error" if sc.false_alarm == 1 else None

    if sc.false_rejection == 1:
        if lbl.kind in ("ocr", "speech") and (sc.vr_at_5 or 0) == 0:
            return "missing_ocr_asr"
        return "rejection_error"

    if (sc.vr_at_5 or 0) == 0:
        return "missing_ocr_asr" if lbl.kind in ("ocr", "speech") else "missed_video"

    if (sc.r5_05 or 0) == 0:
        return "wrong_boundary"

    if lbl.kind == "order" and (sc.order_at_1 or 0) == 0:
        return "wrong_order"

    if (sc.r1_05 or 0) == 0:
        return "wrong_boundary"

    return None


def build_error_analysis_report(
    store: IndexStore,
    labels: list[QueryLabel],
    scores: list[PerQueryScore],
    data_root: Path,
    out_dir: Path,
    max_cases: int = 10,
) -> list[dict[str, object]]:
    """Xuất báo cáo chi tiết tối đa 10 ca sai kèm ảnh dải phim kiểm chứng (`Contact Sheet`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lbl_map = {l.qid: l for l in labels}
    cases: list[dict[str, object]] = []

    for sc in scores:
        lbl = lbl_map[sc.qid]
        category = classify_failure_case(lbl, sc)
        if category is None:
            continue

        target_vid = sc.top1_vid or (lbl.answers[0].vid if lbl.answers else next(iter(store.videos)))
        center_ms = (
            sc.top1_start_ms
            if sc.top1_start_ms is not None
            else (lbl.answers[0].start_ms if lbl.answers else 0)
        )
        v_frames = store.frames_by_vid.get(target_vid, [])
        tiles: list[tuple[Path, int, str]] = []
        for offset, tag in ((-4000, "Trước -4s"), (0, "Mốc xét"), (4000, "Sau +4s")):
            t_ms = max(0, center_ms + offset)
            if v_frames:
                _, pts, rel = min(v_frames, key=lambda f: abs(f[1] - t_ms))
                tiles.append((data_root / "thumbs" / rel, pts, f"{target_vid} {tag}"))
            else:
                tiles.append((data_root / "thumbs" / f"{target_vid}_0000.jpg", t_ms, f"{target_vid} {tag}"))

        sheet_file = out_dir / f"case_{len(cases) + 1:02d}_{sc.qid}_{category}.png"
        render_contact_sheet(tiles, sheet_file)

        cases.append(
            {
                "qid": sc.qid,
                "kind": lbl.kind,
                "query": lbl.query,
                "failure_category": category,
                "predicted": (sc.top1_vid, sc.top1_start_ms, sc.top1_end_ms, sc.status),
                "ground_truth": [(a.vid, a.start_ms, a.end_ms) for a in lbl.answers],
                "contact_sheet": sheet_file.name,
            }
        )
        if len(cases) >= max_cases:
            break

    (out_dir / "error_cases_top10.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Đo biến thể ngôn ngữ và xuất 10 ca sai kèm Contact Sheet")
    parser.add_argument("--index", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--config", default="configs/D1.yaml")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out-dir", default="runs/dev_diagnostics")
    args = parser.parse_args()

    cfg = ExperimentConfig.from_yaml(args.config)
    store = IndexStore.open(args.index, verify_hashes=True)
    try:
        labels = load_labels_jsonl(args.labels)
        enc_id = str(store.manifest["encoder_id"])
        img_enc = (
            DeterministicBagEncoder(dim=store.dim, encoder_id=enc_id)
            if enc_id.startswith("mock/")
            else Siglip2Encoder(model_id=enc_id)
        )
        txt_enc = None
        if store.manifest.get("text_encoder_id"):
            tid = str(store.manifest["text_encoder_id"])
            txt_enc = (
                DeterministicBagEncoder(dim=int(store.manifest.get("text_dim", 64)), encoder_id=tid)
                if tid.startswith("mock/")
                else VietnameseTextEncoder(model_id=tid)
            )

        base_scores = [
            score_single_query(lbl, search_index(store, lbl.query, cfg, image_encoder=img_enc, text_encoder=txt_enc, k=5))
            for lbl in labels
        ]
        suites = generate_robustness_suites(labels)
        robust_summary: dict[str, object] = {}
        for s_name, s_labels in suites.items():
            if not s_labels:
                continue
            s_scores = [
                score_single_query(l, search_index(store, l.query, cfg, image_encoder=img_enc, text_encoder=txt_enc, k=5))
                for l in s_labels
            ]
            agg = aggregate_scores(f"{cfg.config_id}_{s_name.upper()}", "dev", s_scores)
            robust_summary[s_name] = {
                "queries": agg.positive_queries,
                "r5_05": f"{agg.r5_05_hits}/{agg.positive_queries}",
                "r1_05": f"{agg.r1_05_hits}/{agg.positive_queries}",
                "order1": f"{agg.order1_hits}/{agg.order_queries}" if agg.order_queries else "n/a",
            }

        out_path = Path(args.out_dir)
        cases = build_error_analysis_report(store, labels, base_scores, Path(args.data_root), out_path)
        report = {"robustness_suites": robust_summary, "error_cases_logged": len(cases)}
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        store.close()


if __name__ == "__main__":
    main()
