"""Huấn luyện và kiểm định chéo Leave-One-Video-Out (LOVO-CV) bộ xếp hạng lại `sir.reranker`."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.contracts import ExperimentConfig, QueryLabel
from sir.encoders import DeterministicBagEncoder, Siglip2Encoder, VietnameseTextEncoder
from sir.evaluate import aggregate_scores, load_labels_jsonl, score_single_query
from sir.reranker import (
    FEATURE_NAMES,
    PRIOR_WEIGHTS,
    RerankTrainingQuery,
    train_pairwise_reranker,
)
from sir.search import compute_tiou, search_index
from sir.storage import IndexStore
from sir.vietnamese import fold_vietnamese_ascii


def collect_candidate_pool_for_query(
    store: IndexStore,
    lbl: QueryLabel,
    query_text: str,
    base_cfg: ExperimentConfig,
    *,
    image_encoder,
    text_encoder,
) -> RerankTrainingQuery | None:
    """Thu thập tập ứng viên và vector 10 đặc trưng trước bước xếp hạng cuối cho câu đơn sự kiện."""
    if lbl.kind in ("none", "order"):
        return None

    # Lấy tập ứng viên rộng (k=20, tắt cổng từ chối để giữ cả ứng viên nhiễu làm mẫu âm cặp)
    probe_cfg = base_cfg.model_copy(
        update={
            "enable_rejection": False,
            "use_learned_reranker": False,
            "dedup_tiou_threshold": 0.85,
        }
    )
    # Dùng đúng đặc trưng của bước xếp hạng, trước khi rút gọn bằng chứng cho giao diện.
    feats: list[np.ndarray] = []
    resp = search_index(
        store, query_text, probe_cfg, image_encoder=image_encoder, text_encoder=text_encoder,
        k=20, candidate_features=feats,
    )
    if len(feats) != len(resp.hits):
        raise ValueError(f"{lbl.qid}: thiếu đặc trưng cho truy vấn đơn sự kiện")
    if not feats:
        # Không có ứng viên là một lần trượt, vẫn phải tính vào mẫu số LOVO.
        feats.append(np.zeros(len(FEATURE_NAMES)))
    tious: list[float] = []
    for h in resp.hits:
        best_tiou = max(
            (
                compute_tiou(h.start_ms, h.end_ms, ans.start_ms, ans.end_ms)
                for ans in lbl.answers
                if ans.vid == h.vid
            ),
            default=0.0,
        )
        tious.append(best_tiou)

    target_vids = tuple(sorted({a.vid for a in lbl.answers}))
    return RerankTrainingQuery(
        qid=lbl.qid,
        target_vids=target_vids,
        features=np.vstack(feats),
        tious=np.asarray(tious or [0.0], dtype=np.float64),
    )


def evaluate_full_suite(
    store: IndexStore,
    labels: list[QueryLabel],
    cfg: ExperimentConfig,
    *,
    image_encoder,
    text_encoder,
    no_diacritics: bool = False,
) -> dict[str, object]:
    scores = []
    for lbl in labels:
        q = fold_vietnamese_ascii(lbl.query) if no_diacritics else lbl.query
        resp = search_index(store, q, cfg, image_encoder=image_encoder, text_encoder=text_encoder, k=5)
        scores.append(score_single_query(lbl, resp))
    split_name = str(store.manifest.get("split", "ext"))
    return asdict(aggregate_scores(cfg.config_id, split_name, scores))


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện và kiểm định chéo LOVO-CV cho bộ xếp hạng D1")
    parser.add_argument("--index", default="index/ext-vn-12")
    parser.add_argument("--labels", default="labels/ext_vn12_eval.jsonl")
    parser.add_argument("--config", default="configs/D1.yaml")
    parser.add_argument("--l2-reg", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--out-weights", default="configs/reranker_d1.json")
    parser.add_argument("--out-report", default="benchmarks/ext_vn12/reranker_cv_report.json")
    args = parser.parse_args()

    base_cfg = ExperimentConfig.from_yaml(args.config).model_copy(update={"use_learned_reranker": False})
    store = IndexStore.open(args.index, verify_hashes=True)
    try:
        if store.manifest["split"] == "test":
            raise ValueError("Không huấn luyện trên tập Test")
        labels = load_labels_jsonl(args.labels)
        if not labels or any(lbl.split != store.manifest["split"] for lbl in labels):
            raise ValueError("Bộ nhãn rỗng hoặc khác tập với chỉ mục")
        if any(a.vid not in store.videos or a.end_ms > store.videos[a.vid].duration_ms
               for lbl in labels for a in lbl.answers):
            raise ValueError("Có đáp án ngoài chỉ mục hoặc quá thời lượng video")
        enc_id = str(store.manifest["encoder_id"])
        txt_id = str(store.manifest.get("text_encoder_id") or "")
        img_enc = (
            DeterministicBagEncoder(dim=store.dim, encoder_id=enc_id)
            if enc_id.startswith("mock/")
            else Siglip2Encoder(model_id=enc_id)
        )
        txt_enc = (
            DeterministicBagEncoder(dim=store.dim, encoder_id=txt_id or enc_id)
            if (not txt_id or txt_id.startswith("mock/"))
            else VietnameseTextEncoder(model_id=txt_id)
        )
        print("[1/4] Thu thập tập ứng viên đa phương thức (có dấu + không dấu)...")
        pool: list[RerankTrainingQuery] = []
        for lbl in labels:
            for tag, q_txt in (("acc", lbl.query), ("plain", fold_vietnamese_ascii(lbl.query))):
                sample = collect_candidate_pool_for_query(
                    store, lbl.model_copy(update={"qid": f"{lbl.qid}_{tag}"}), q_txt, base_cfg,
                    image_encoder=img_enc, text_encoder=txt_enc,
                )
                if sample is not None:
                    pool.append(sample)
        print(f"      Thu được {len(pool)} mẫu truy vấn đơn sự kiện trên {len(store.videos)} video.")

        print(f"[2/4] Chạy kiểm định chéo {len(store.videos)}-fold Leave-One-Video-Out (LOVO-CV)...")
        all_vids = sorted(store.videos.keys())
        oof_by_qid: dict[str, tuple[int, int, int, int]] = {}
        fold_summaries: list[dict[str, object]] = []

        for held_vid in all_vids:
            train_sub = [s for s in pool if held_vid not in s.target_vids]
            # Một câu có thể khớp nhiều video (PUB08). Chỉ chấm một lần, ở mã nhỏ nhất.
            val_sub = [s for s in pool if held_vid == min(s.target_vids)]
            if not val_sub:
                continue
            fold_model, fold_stats = train_pairwise_reranker(
                train_sub, l2_reg=args.l2_reg, steps=args.steps
            )
            f_05, f_07 = 0, 0
            p_05, p_07 = 0, 0
            for s in val_sub:
                pred_idx = int(np.argmax(fold_model.score_batch(s.features)))
                prior_idx = int(np.argmax(s.features @ PRIOR_WEIGHTS))
                h05 = int(s.tious[pred_idx] >= 0.5)
                h07 = int(s.tious[pred_idx] >= 0.7)
                b05 = int(s.tious[prior_idx] >= 0.5)
                b07 = int(s.tious[prior_idx] >= 0.7)
                f_05 += h05
                f_07 += h07
                p_05 += b05
                p_07 += b07
                oof_by_qid[s.qid] = (h05, h07, b05, b07)
            fold_summaries.append(
                {
                    "held_out_video": held_vid,
                    "num_queries": len(val_sub),
                    "prior_r1_05": p_05,
                    "oof_r1_05": f_05,
                    "prior_r1_07": p_07,
                    "oof_r1_07": f_07,
                    "train_loss_final": fold_stats["final_loss"],
                }
            )
            print(
                f"      Fold {held_vid}: OOF R@1@0.5 = {f_05}/{len(val_sub)} (prior {p_05}/{len(val_sub)}) | "
                f"OOF R@1@0.7 = {f_07}/{len(val_sub)} (prior {p_07}/{len(val_sub)})"
            )

        oof_total = len(oof_by_qid)
        if oof_total != len(pool):
            raise ValueError("Truy vấn LOVO thiếu video đích hoặc trùng mã")
        oof_r1_05 = sum(v[0] for v in oof_by_qid.values())
        oof_r1_07 = sum(v[1] for v in oof_by_qid.values())
        prior_r1_05 = sum(v[2] for v in oof_by_qid.values())
        prior_r1_07 = sum(v[3] for v in oof_by_qid.values())

        print(
            f"      => Tổng hợp LOVO-CV Out-of-Fold: R@1@0.5 = {oof_r1_05}/{oof_total} "
            f"(prior {prior_r1_05}/{oof_total}), R@1@0.7 = {oof_r1_07}/{oof_total} (prior {prior_r1_07}/{oof_total})"
        )

        print("[3/4] Huấn luyện mô hình cuối trên toàn bộ tập huấn luyện và lưu trọng số...")
        final_model, final_stats = train_pairwise_reranker(
            pool, l2_reg=args.l2_reg, steps=args.steps
        )
        meta = {
            "training_corpus": store.version,
            "l2_reg": args.l2_reg,
            "steps": args.steps,
            "fit_stats": final_stats,
            "lovo_cv_out_of_fold": {
                "evaluated_single_event_instances": oof_total,
                "prior_r1_05": prior_r1_05,
                "oof_r1_05": oof_r1_05,
                "prior_r1_07": prior_r1_07,
                "oof_r1_07": oof_r1_07,
            },
        }
        weights_path = final_model.save(args.out_weights, metadata=meta)
        for name, pw, lw in zip(FEATURE_NAMES, PRIOR_WEIGHTS, final_model.weights):
            print(f"      {name:<20s}: prior={pw:.3f} -> learned={lw:.4f}")

        print(f"[4/4] Đánh giá trên toàn bộ bộ câu ({len(labels)} câu có dấu + {len(labels)} câu không dấu)...")
        trained_cfg = base_cfg.model_copy(
            update={"use_learned_reranker": True, "reranker_path": str(weights_path)}
        )
        acc_prior = evaluate_full_suite(store, labels, base_cfg, image_encoder=img_enc, text_encoder=txt_enc)
        acc_learned = evaluate_full_suite(store, labels, trained_cfg, image_encoder=img_enc, text_encoder=txt_enc)
        plain_prior = evaluate_full_suite(
            store, labels, base_cfg, image_encoder=img_enc, text_encoder=txt_enc, no_diacritics=True
        )
        plain_learned = evaluate_full_suite(
            store, labels, trained_cfg, image_encoder=img_enc, text_encoder=txt_enc, no_diacritics=True
        )

        report = {
            "weights_file": str(args.out_weights),
            "feature_names": list(FEATURE_NAMES),
            "learned_weights": [round(float(x), 6) for x in final_model.weights],
            "fit_stats": final_stats,
            "lovo_cv": meta["lovo_cv_out_of_fold"],
            "folds": fold_summaries,
            "index": store.version,
            "out_of_fold_by_query": {
                qid: dict(zip(("learned_05", "learned_07", "prior_05", "prior_07"), row))
                for qid, row in sorted(oof_by_qid.items())
            },
            "end_to_end_ext_vn12" if store.version == "ext-vn-12" else "end_to_end": {
                "accented_prior": acc_prior,
                "accented_learned": acc_learned,
                "unaccented_prior": plain_prior,
                "unaccented_learned": plain_learned,
            },
        }
        out_rep = Path(args.out_report)
        out_rep.parent.mkdir(parents=True, exist_ok=True)
        out_rep.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("      Accented  learned:", acc_learned)
        print("      Unaccented learned:", plain_learned)
    finally:
        store.close()


if __name__ == "__main__":
    main()
