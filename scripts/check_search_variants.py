"""Chấm các cách nhập tiếng Việt qua máy chủ cục bộ, chỉ dùng nhãn ngoài miền."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import unicodedata
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_robustness_and_error_report import generate_robustness_suites
from sir.contracts import QueryLabel, SearchResponse
from sir.evaluate import aggregate_scores, load_labels_jsonl, score_single_query
from sir.vietnamese import fold_vietnamese_ascii


def generate_typing_variants(labels: list[QueryLabel]) -> dict[str, list[QueryLabel]]:
    """Giữ cả câu âm, mã câu và các đáp án để đối chiếu từng cách nhập."""
    def keep_case(text: str) -> str:
        return "".join(
            fold_vietnamese_ascii(c).upper() if c.isupper() else fold_vietnamese_ascii(c)
            for c in unicodedata.normalize("NFC", text)
        )

    variants = {
        "upper": lambda q: fold_vietnamese_ascii(q).upper(),
        "prefix": lambda q: "tim doan video " + fold_vietnamese_ascii(q),
        "preserve_case": keep_case,
    }
    return {
        key: [label.model_copy(update={"query": transform(label.query)}) for label in labels]
        for key, transform in variants.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=Path("labels/public_vn_eval.jsonl"))
    parser.add_argument("--index-name", default="public-vn-v1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    labels = load_labels_jsonl(args.labels)
    if not labels or any(label.split != "ext" for label in labels):
        parser.error("Chỉ dùng nhãn ngoài miền (split=ext).")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, suites in (
        ("typing_variants", generate_typing_variants(labels)),
        ("robustness_ext", generate_robustness_suites(labels)),
    ):
        report = {}
        for name, items in suites.items():
            if not items:
                continue
            scores, examples = [], []
            for label in items:
                request = urllib.request.Request(
                    f"http://127.0.0.1:{args.port}/api/search",
                    data=json.dumps({"query": label.query, "config_id": "D1", "k": 5}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    result = SearchResponse.model_validate_json(response.read())
                if result.index != args.index_name or result.config_id != "D1":
                    raise ValueError("Máy chủ đang chạy chỉ mục hoặc cấu hình khác.")
                score = score_single_query(label, result)
                scores.append(score)
                examples.append({
                    "query": label.query, "clauses": result.clauses, "restored": result.restored_clauses,
                    "diacritics_status": result.diacritics_status, "score": asdict(score),
                })
            agg = aggregate_scores("D1", "ext", scores)
            report[name] = {"index": args.index_name, "summary": asdict(agg), "examples": examples}
            print(f"{name} · R@1 {agg.r1_05_hits}/{agg.positive_queries} · R@5 {agg.r5_05_hits}/{agg.positive_queries}")
        (args.out_dir / f"{filename}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
