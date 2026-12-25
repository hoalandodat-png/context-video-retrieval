"""Các trường hợp chữ/lời bị che bởi kết quả hình ảnh và cửa sổ gối nhau."""

from pathlib import Path

import pytest

from sir.contracts import ExperimentConfig
from sir.encoders import DeterministicBagEncoder
from sir.search import search_index
from sir.storage import FrameRecord, IndexStore, RawEvidenceRecord, ShotRecord, VideoRecord, build_index_atomic


@pytest.fixture()
def search(tmp_path: Path):
    enc = DeterministicBagEncoder(dim=256)
    cfg = ExperimentConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs/D1.yaml")
    first = "Cổng kiểm soát hành lý mở cửa"
    second = "Hành khách đi qua cầu dẫn"
    # Cố tình đặt ảnh minh hoạ theo thứ tự ngược với phát ngôn thật.
    frames = [FrameRecord("V01", s * 1000, f"{s}.jpg") for s in range(48)]
    captions = ["bầu trời không mây"] * len(frames)
    captions[1], captions[5] = second, first
    captions[29:36] = ["xe đạp màu cam"] * 7
    rows = [
        RawEvidenceRecord("V01", "ASR", 12200, 15800, first),
        RawEvidenceRecord("V01", "ASR", 16100, 19900, second),
        RawEvidenceRecord("V01", "OCR", 22000, 24000, "CHUYẾN BAY VN123"),
        RawEvidenceRecord("V01", "OCR", 22000, 24000, "CỬA 9-1-1"),
        RawEvidenceRecord("V01", "OCR", 26000, 28000, "CHUYẾN BAY VN777"),
        RawEvidenceRecord("V01", "OCR", 30000, 32000, "CỬA 15"),
    ]
    idx = build_index_atomic(
        tmp_path / "text-test", version="text-test", split="dev", encoder_id=enc.encoder_id,
        videos=[VideoRecord("V01", "v.mp4", 48000, "S1", "dev", "Tự quay", "sha")],
        frames=frames, frame_vectors=enc.encode_texts(captions), evidences=rows,
        shots=[ShotRecord("V01", 0, 29000), ShotRecord("V01", 29000, 36000),
               ShotRecord("V01", 36000, 48000)],
    )
    store = IndexStore.open(idx)
    try:
        def run(query: str, **options):
            return search_index(store, query, cfg.model_copy(update=options), image_encoder=enc)
        yield run
    finally:
        store.close()


def test_speech_midpoints_override_conflicting_visual_events(search):
    a = "Cổng kiểm soát hành lý mở cửa"
    b = "Hành khách đi qua cầu dẫn"
    hit = search(f"{a} rồi {b}").hits[0]
    assert hit.anchors_ms == [14000, 18000]
    assert hit.anchor_frame_id == 14
    assert (hit.start_ms, hit.end_ms) == (12200, 19900)
    assert search(f"{b} rồi {a}").diagnostic_reason == "excluded_by_ordering"
    assert search(f"{a} rồi {a}").status == "no_match"
    assert search("Cong kiem soat hanh ly mo cua roi hanh khach di qua cau dan").hits[0].anchors_ms == [
        14000, 18000
    ]


def test_ocr_codes_must_coexist_and_respect_clause_order(search):
    result = search("Bảng chuyến bay VN123 cửa 9-1-1")
    assert result.hits[0].anchors_ms == [23000]
    snippet = result.hits[0].evidence[0].snippet
    assert "VN123" in snippet and "9-1-1" in snippet
    assert search("Bảng chuyến bay VN123 cửa 1-9-1").diagnostic_reason == "missing_number_token"
    assert search("Bảng chuyến bay VN777 cửa 15").status == "no_match"
    assert search("Chuyến bay VN123 rồi chuyến bay VN777").status == "ok"
    assert search("Chuyến bay VN777 rồi chuyến bay VN123").status == "no_match"


def test_visual_query_covers_short_shot_across_window_edge(search):
    hit = search("xe đạp màu cam").hits[0]
    assert (hit.start_ms, hit.end_ms) == (29000, 36000)
    assert hit.anchor_frame_id == next(f.frame_id for f in hit.filmstrip if f.role == "anchor")


def test_restoration_uses_consensus_and_preserves_raw_clauses(search, monkeypatch):
    from sir import diacritics

    class Stub:
        def predict(self, text):
            # "chuyện" cần hai dòng OCR đồng thuận để sửa thành "chuyến".
            return text.replace("chuyen", "chuyện").replace("cua", "cửa")

    monkeypatch.setattr(DeterministicBagEncoder, "device", "cpu", raising=False)
    monkeypatch.setattr(diacritics, "_load", lambda device: Stub())
    result = search("Chuyen bay VN123 roi chuyen bay VN777")
    assert result.diacritics_status == "restored"
    assert result.clauses == ["Chuyen bay VN123", "chuyen bay VN777"]
    assert result.restored_clauses == ["Chuyến bay VN123", "chuyến bay VN777"]
    assert result.status == "ok"
    assert search("Chuyen bay VN123 cua 1-9-1").diagnostic_reason == "missing_number_token"
    assert search("Chuyen bay VN123", enable_ocr=False).restored_clauses == ["Chuyện bay VN123"]
    assert search("Chuyen bay VN123", restore_diacritics=False).diacritics_status == "disabled"
