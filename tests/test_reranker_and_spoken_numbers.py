"""Kiểm thử chuẩn hóa số đếm ghép tiếng Việt và bộ xếp hạng lại tuyến tính theo cặp (`sir.reranker`)."""

from pathlib import Path
import numpy as np

from sir.reranker import (
    FEATURE_NAMES,
    PRIOR_WEIGHTS,
    PairwiseLinearReranker,
    RerankTrainingQuery,
    build_candidate_feature_vector,
    train_pairwise_reranker,
)
from sir.vietnamese import extract_number_or_code_tokens


def test_ingest_skips_punctuation_before_embedding_and_storage(tmp_path: Path, monkeypatch) -> None:
    import json
    import sys
    from sir import ingest
    from sir.storage import IndexStore

    manifest = tmp_path / "source.csv"
    manifest.write_text(
        "vid,rel_path,duration_ms,source_group,split,rights,sha256\n"
        "V01,playback/V01.mp4,5000,S1,dev,CC0,sha\n", encoding="utf-8",
    )
    asr = tmp_path / "asr.jsonl"
    asr.write_text("".join(
        json.dumps(dict(vid="V01", kind="ASR", start_ms=i * 1000, end_ms=i * 1000 + 900, text=text)) + "\n"
        for i, text in enumerate(["xin chào", " . ", "...", "các bạn"])
    ), encoding="utf-8")
    idx = tmp_path / "idx"
    monkeypatch.setattr(sys, "argv", ["sir.ingest", "--mock", "--manifest", str(manifest),
                                     "--data-root", str(tmp_path), "--out", str(idx), "--asr-jsonl", str(asr)])
    ingest.main()
    store = IndexStore.open(idx, verify_hashes=True)
    try:
        assert store.manifest["counts"]["asr"] == 2
        assert store.text_evidence_ids.tolist() == [1, 2]
        assert store.text_vectors.shape[0] == 2
    finally:
        store.close()


def test_vietnamese_spoken_compound_numbers_accented_and_ascii() -> None:
    # Số đếm ghép tiếng Việt có dấu và không dấu
    assert extract_number_or_code_tokens("nhiệt độ lên tới ba mươi tám độ") == ["38"]
    assert extract_number_or_code_tokens("nhiet do len toi ba muoi lam do") == ["35"]
    assert extract_number_or_code_tokens("chà tay ít nhất hai mươi giây") == ["20"]
    assert extract_number_or_code_tokens("có ít nhất sáu chục phần trăm cồn") == ["60"]
    assert extract_number_or_code_tokens("lên tới bảy mươi đến một trăm bộ hồ sơ") == ["100", "70"]
    assert extract_number_or_code_tokens("chín mươi hai tuổi") == ["92"]

    # Không bắt nhầm hư từ / từ đơn không phải số ghép hoặc tháng lịch lẻ
    assert extract_number_or_code_tokens("thang gỗ là lối duy nhất nếu không thanh toán") == []
    assert extract_number_or_code_tokens("phía trên là một tầng lửng") == []
    assert extract_number_or_code_tokens("ẩm ướt từ tháng năm đến tháng mười") == []


def test_pairwise_linear_reranker_preserves_prior_scale_and_improves_margin(tmp_path: Path) -> None:
    f_pos = build_candidate_feature_vector(
        vote_image=0.010,
        vote_asr=0.026,
        vote_ocr=0.0,
        vote_asr_sem=0.009,
        vote_plateau=0.003,
        vote_scene_ocr=0.0,
        speech_corrob=0.004,
        best_lexical_cov=0.75,
        visual_margin=0.01,
        active_core_channels=2,
    )
    f_neg = build_candidate_feature_vector(
        vote_image=0.033,
        vote_asr=0.0,
        vote_ocr=0.0,
        vote_asr_sem=0.0,
        vote_plateau=0.003,
        vote_scene_ocr=0.0,
        speech_corrob=0.0,
        best_lexical_cov=0.0,
        visual_margin=0.02,
        active_core_channels=1,
    )
    prior_model = PairwiseLinearReranker()
    assert len(prior_model.weights) == len(FEATURE_NAMES)
    assert abs(prior_model.score(f_pos) - float(PRIOR_WEIGHTS @ f_pos)) < 1e-12

    sample = RerankTrainingQuery(
        qid="Q1",
        target_vids=("V01",),
        features=np.vstack([f_pos, f_neg]),
        tious=np.array([0.85, 0.0], dtype=np.float64),
    )
    learned, stats = train_pairwise_reranker([sample], l2_reg=0.5, steps=200)
    assert stats["num_pairs"] == 1
    assert stats["final_loss"] < stats["initial_loss"]
    assert abs(float(np.mean(learned.weights[:6])) - 1.0) < 1e-6
    assert (learned.score(f_pos) - learned.score(f_neg)) > (
        prior_model.score(f_pos) - prior_model.score(f_neg)
    )

    saved = learned.save(tmp_path / "reranker.json", metadata=stats)
    reloaded = PairwiseLinearReranker.load(saved)
    assert np.allclose(learned.weights, reloaded.weights)
