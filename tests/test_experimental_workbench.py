"""Kiểm thử giao diện đối chứng A/B, ghi đè tham số phiên, lọc watermark đa hộp và gộp bằng chứng."""

from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np

from scripts.ocr_worker import _partition_same_shape_batches
from sir.api import create_app
from sir.contracts import EvidenceItem
from sir.encoders import DeterministicBagEncoder
from sir.search import _compact_display_evidences
from sir.storage import FrameRecord, RawEvidenceRecord, VideoRecord, build_index_atomic, preprocess_ocr_records


def test_multibox_watermark_filter_and_evidence_compaction() -> None:
    # Mỗi khung hình có 3 hộp chữ khác nhau; 1 hộp là banner cố định có dao động dấu ("HỆ THỐNG" vs "HÊ THỐNG")
    raw_ocr: list[RawEvidenceRecord] = []
    for sec in range(6):
        banner_txt = "QUA HỆ THỐNG BƯU ĐIỆN" if sec % 2 == 0 else "QUA HÊ THỐNG BƯU ĐIỆN"
        logo_txt = "VOA EXPRESS" if sec % 2 == 0 else "VOAEXPRESS"
        raw_ocr.append(RawEvidenceRecord("V01", "OCR", sec * 1000, sec * 1000 + 1000, banner_txt, conf=0.95))
        raw_ocr.append(RawEvidenceRecord("V01", "OCR", sec * 1000, sec * 1000 + 1000, logo_txt, conf=0.94))
        raw_ocr.append(RawEvidenceRecord("V01", "OCR", sec * 1000, sec * 1000 + 1000, f"NOI DUNG RIENG {sec}", conf=0.90))
        raw_ocr.append(RawEvidenceRecord("V01", "OCR", sec * 1000, sec * 1000 + 1000, f"PHU DE {sec}", conf=0.88))

    cleaned = preprocess_ocr_records(raw_ocr)
    # Banner và logo dao động dấu / khoảng trắng xuất hiện ở 6/6 khung hình (100% > 60%) phải bị lọc sạch!
    assert all("BƯU ĐIỆN" not in r.raw_text and "VOA" not in r.raw_text.upper() for r in cleaned)
    assert len(cleaned) == 12

    # Gộp thẻ ASR và ASR_SEM trùng khoảng thời gian thành ASR+SEM duy nhất
    evs = [
        EvidenceItem(kind="ASR", at_ms=4000, end_ms=9000, raw_score=2.1, snippet="Chi phí đã thanh toán"),
        EvidenceItem(kind="ASR_SEM", at_ms=4000, end_ms=9000, raw_score=0.92, snippet="Chi phí đã thanh toán"),
    ]
    compacted = _compact_display_evidences(evs)
    assert len(compacted) == 1
    assert compacted[0].kind == "ASR+SEM"


def test_workbench_endpoints_ab_compare_overrides_corpus_and_benchmark(tmp_path: Path) -> None:
    enc = DeterministicBagEncoder(dim=64)
    idx_dir = build_index_atomic(
        tmp_path / "index" / "demo-smoke",
        version="demo-smoke",
        split="dev",
        encoder_id=enc.encoder_id,
        videos=[VideoRecord("V01", "playback/V01.mp4", 60_000, "SG_1", "dev", "Tu quay", "sha")],
        frames=[FrameRecord("V01", s * 1000, f"V01_{s:04d}.jpg") for s in range(60)],
        frame_vectors=enc.encode_texts(
            ["mở sổ xanh" if 34 <= s < 38 else ("kẹp tờ giấy vàng" if 41 <= s < 46 else "bàn học") for s in range(60)]
        ),
        evidences=[
            RawEvidenceRecord("V01", "ASR", 4_000, 8_000, "Chiều nay học hình học"),
            RawEvidenceRecord("V01", "OCR", 12_000, 16_000, "ĐỀ SỐ 12", conf=0.97),
        ],
        text_encoder_id=enc.model_id,
        asr_text_vectors=enc.encode_texts(["Chiều nay học hình học"]),
    )

    app = create_app(index_dir=idx_dir, data_root=tmp_path / "data", image_encoder=enc, text_encoder=enc)
    client = TestClient(app)

    # 1. /api/search có overrides nóng + giải phẫu channel_votes + timings
    r_s = client.post(
        "/api/search",
        json={
            "query": "ĐỀ SỐ 12",
            "config_id": "D1",
            "overrides": {"alpha_ocr": 3.5, "halo_ms": 6000},
            "k": 3,
        },
    )
    assert r_s.status_code == 200
    s_body = r_s.json()
    assert s_body["config_id"] == "D1*"
    assert s_body["timings"]["total_ms"] >= 0.0
    assert len(s_body["hits"][0]["channel_votes"]) >= 1

    # 2. /api/ab-compare giữa A1 (chỉ ảnh) và D1 (đa kênh) trên câu hỏi thẻ chữ "ĐỀ SỐ 12"
    r_ab = client.post(
        "/api/ab-compare",
        json={"query": "ĐỀ SỐ 12", "left_config_id": "A1", "right_config_id": "D1", "k": 3},
    )
    assert r_ab.status_code == 200
    ab_body = r_ab.json()
    assert ab_body["right"]["status"] == "ok"
    assert len(ab_body["diff_summary"]) >= 1

    # 3. /api/corpus trả danh sách video, shots, ASR & OCR
    r_cp = client.get("/api/corpus?vid=V01")
    assert r_cp.status_code == 200
    cp_body = r_cp.json()
    assert cp_body["selected_vid"] == "V01"
    assert len(cp_body["asr"]) == 1
    assert len(cp_body["ocr"]) == 1

    # 4. /api/quick-benchmark chạy đối sánh 7 cấu hình A1..D1 trên sample_v01.jsonl
    r_bm = client.post("/api/quick-benchmark")
    assert client.post("/api/quick-benchmark?unseen=true").status_code == 422
    assert r_bm.status_code == 200
    assert len(r_bm.json()["rows"]) == 7

    full = client.post("/api/quick-benchmark?full=true").json()
    assert len(full["rows"]) == 10
    assert full["rows"][-1]["config_id"] == "D1"
    assert full["rows"][-1]["r5_07"].endswith("/1")
    pos, neg = full["d1_cases"]
    assert pos["answers"][0]["vid"] == "V01"
    assert pos["order1"] == 1 and len(pos["top1"]["anchors_ms"]) == 2
    assert neg["top1"] is None and neg["false_alarm"] == 0
    assert not neg["answers"]

    ascii_run = client.post("/api/quick-benchmark?full=true&no_diacritics=true").json()
    assert ascii_run["no_diacritics"] and not full["no_diacritics"]
    assert ascii_run["d1_cases"][0]["query"] == "mo so xanh roi kep to giay vang"
    assert ascii_run["d1_cases"][0]["answers"] == pos["answers"]
    assert ascii_run["rows"][-1]["unavailable_queries"] == 2
    assert ascii_run["rows"][-1]["restored_queries"] == 0


def test_ocr_worker_partitions_mixed_aspect_ratio_batches() -> None:
    items = [
        (Path("EXT04_0000.jpg"), "EXT04", 0, 2000, np.zeros((360, 640, 3), dtype=np.uint8)),
        (Path("EXT04_0002.jpg"), "EXT04", 2000, 4000, np.zeros((360, 640, 3), dtype=np.uint8)),
        (Path("EXT05_0000.jpg"), "EXT05", 0, 2000, np.zeros((480, 640, 3), dtype=np.uint8)),
        (Path("EXT05_0002.jpg"), "EXT05", 2000, 4000, np.zeros((480, 640, 3), dtype=np.uint8)),
        (Path("EXT08_0000.jpg"), "EXT08", 0, 2000, np.zeros((360, 640, 3), dtype=np.uint8)),
    ]
    batches = _partition_same_shape_batches(items, batch_size=8)
    assert [len(b) for b in batches] == [2, 2, 1]
    for b in batches:
        shapes = {x[4].shape for x in b}
        assert len(shapes) == 1
