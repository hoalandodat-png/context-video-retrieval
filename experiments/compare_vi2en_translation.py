"""Đối chứng mã hóa tiếng Việt trực tiếp so với dịch sang tiếng Anh trên nhánh hình ảnh (`A1`).

- Đặt riêng trong `experiments/` để tách trọng số `VinAIResearch/VinAI_Translate`
  (`vinai-translate-vi2en-v2`, giấy phép `GNU AGPL-3.0`) khỏi gói `sir/`.
- Giữ cố định chỉ mục ảnh `SigLIP 2`, lưới cửa sổ thời gian và công thức chấm; chỉ thay câu truy vấn
  đưa vào tháp văn bản rồi đếm số câu Thắng / Hòa / Thua (`Win / Tie / Loss`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.contracts import ExperimentConfig, QueryLabel
from sir.encoders import DeterministicBagEncoder, QueryEncoderProtocol, Siglip2Encoder
from sir.evaluate import load_labels_jsonl, score_single_query
from sir.search import search_index
from sir.storage import IndexStore


def translate_vi_to_en_vinai(texts: list[str], model_id: str = "VinAI/vinai-translate-vi2en-v2") -> list[str]:
    """Dịch danh sách câu tiếng Việt sang tiếng Anh bằng VinAI Translate (chỉ chạy trong `.venv-exp` tách rời)."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id, src_lang="vi_VN")
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id).to(device)
    model.eval()

    en_code = tokenizer.lang_code_to_id["en_XX"]
    outputs: list[str] = []
    for txt in texts:
        encoded = tokenizer(txt, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **encoded,
                decoder_start_token_id=en_code,
                num_beams=4,
                max_new_tokens=96,
            )
        outputs.append(tokenizer.batch_decode(gen, skip_special_tokens=True)[0].strip())
    return outputs


def compare_direct_vi_vs_translated_en(
    store: IndexStore,
    labels: list[QueryLabel],
    translations: dict[str, str],
    image_encoder: QueryEncoderProtocol,
) -> dict[str, object]:
    """Đếm Thắng / Hòa / Thua ở chỉ số `R@5 (tIoU >= 0,5)` và `R@1 (tIoU >= 0,5)` trên các câu dương."""
    cfg_a1 = ExperimentConfig(
        config_id="A1_COMPARE",
        enable_image=True,
        enable_asr=False,
        enable_ocr=False,
    )

    wins_en: list[str] = []
    wins_vi: list[str] = []
    ties: list[str] = []

    for lbl in labels:
        if lbl.kind == "none":
            continue
        en_query = translations.get(lbl.qid, lbl.query)
        sc_vi = score_single_query(lbl, search_index(store, lbl.query, cfg_a1, image_encoder=image_encoder, k=5))
        sc_en = score_single_query(lbl, search_index(store, en_query, cfg_a1, image_encoder=image_encoder, k=5))

        rank_tuple_vi = (sc_vi.r1_05 or 0, sc_vi.r5_05 or 0, sc_vi.vr_at_5 or 0)
        rank_tuple_en = (sc_en.r1_05 or 0, sc_en.r5_05 or 0, sc_en.vr_at_5 or 0)
        if rank_tuple_vi > rank_tuple_en:
            wins_vi.append(lbl.qid)
        elif rank_tuple_en > rank_tuple_vi:
            wins_en.append(lbl.qid)
        else:
            ties.append(lbl.qid)

    return {
        "evaluated_positive_queries": len(wins_vi) + len(wins_en) + len(ties),
        "direct_vietnamese_wins": len(wins_vi),
        "translated_english_wins": len(wins_en),
        "ties": len(ties),
        "vi_win_qids": wins_vi,
        "en_win_qids": wins_en,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Đối chứng tiếng Việt trực tiếp vs dịch sang tiếng Anh trên A1")
    parser.add_argument("--index", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--translations-json", default="", help="Tệp JSON {qid: english_query} nếu đã dịch trước")
    parser.add_argument("--run-vinai", action="store_true", help="Gọi trực tiếp VinAI Translate (AGPL-3.0)")
    args = parser.parse_args()

    store = IndexStore.open(args.index, verify_hashes=True)
    try:
        labels = load_labels_jsonl(args.labels)
        if args.translations_json and Path(args.translations_json).is_file():
            trans_map = json.loads(Path(args.translations_json).read_text(encoding="utf-8"))
        elif args.run_vinai:
            en_list = translate_vi_to_en_vinai([l.query for l in labels])
            trans_map = {l.qid: en_q for l, en_q in zip(labels, en_list)}
        else:
            raise SystemExit("Cần truyền --translations-json hoặc bật --run-vinai trong môi trường experiments.")

        enc_id = str(store.manifest["encoder_id"])
        enc: QueryEncoderProtocol = (
            DeterministicBagEncoder(dim=store.dim, encoder_id=enc_id)
            if enc_id.startswith("mock/")
            else Siglip2Encoder(model_id=enc_id)
        )
        res = compare_direct_vi_vs_translated_en(store, labels, trans_map, enc)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    finally:
        store.close()


if __name__ == "__main__":
    main()
