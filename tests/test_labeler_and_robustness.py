"""Kiểm thử công cụ gán nhãn (`sir.labeler`), lập chỉ mục 2 fps, biến thể ngôn ngữ và báo cáo ca sai."""

from pathlib import Path
from fastapi.testclient import TestClient

from experiments.compare_vi2en_translation import compare_direct_vi_vs_translated_en
from scripts.run_robustness_and_error_report import (
    build_error_analysis_report,
    classify_failure_case,
    generate_robustness_suites,
)
from sir.contracts import ExperimentConfig, GroundTruthSpan, QueryLabel
from sir.encoders import DeterministicBagEncoder
from sir.evaluate import score_single_query
from sir.labeler import create_labeler_app, load_specs_from_excel
from sir.search import search_index
from sir.storage import FrameRecord, RawEvidenceRecord, VideoRecord, build_index_atomic


def test_labeler_syncs_120_excel_slots_and_enforces_48h_blind_relabeling(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    xlsx = root / "Theo-doi-Scene-Intelligence-Retrieval.xlsx"

    slots, scenes = load_specs_from_excel(xlsx)
    assert len(scenes) == 30
    assert len(slots) == 120
    assert sum(1 for s in slots if s.split == "dev") == 48
    assert sum(1 for s in slots if s.split == "test") == 72
    assert sum(1 for s in slots if s.relabel_48h) == 20

    app = create_labeler_app(project_root=root, xlsx_path=xlsx, labels_dir=tmp_path / "labels")
    client = TestClient(app)

    # Lưu nhãn lần 1 cho D002 (là 1 trong 20 câu chỉ định gán lại sau 48 giờ)
    r_save = client.post(
        "/api/labeler/save",
        json={
            "mode": "dev",
            "record": {
                "qid": "D002",
                "split": "dev",
                "kind": "image",
                "query": "Cảnh mở cuốn sổ màu xanh trên bàn học",
                "pair_id": None,
                "answers": [{"vid": "V01", "start_ms": 34000, "end_ms": 40000, "events_ms": []}],
            },
        },
    )
    assert r_save.status_code == 200

    # Nếu ghi sai nhóm/cặp so với bảng cấu trúc (vd gán D002 thành kind='none') -> trả 422
    r_bad = client.post(
        "/api/labeler/save",
        json={
            "mode": "dev",
            "record": {
                "qid": "D002",
                "split": "dev",
                "kind": "none",
                "query": "Câu sai nhóm",
                "pair_id": None,
                "answers": [],
            },
        },
    )
    assert r_bad.status_code == 422

    # Ở chế độ `relabel_48h`: hiển thị đúng 20 câu, giữ câu hỏi của D002 nhưng ẩn mốc 34000-40000
    r_blind = client.get("/api/labeler/state?mode=relabel_48h")
    assert r_blind.status_code == 200
    b_data = r_blind.json()
    assert b_data["total_slots"] == 20
    d002_slot = next(s for s in b_data["slots"] if s["qid"] == "D002")
    assert d002_slot.get("blind_query_only") == "Cảnh mở cuốn sổ màu xanh trên bàn học"
    assert "saved" not in d002_slot


def test_extended_evaluations_and_2fps_indexing(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    # Kiểm tra LICENSE & NOTICE
    assert (root / "LICENSE").is_file()
    assert (root / "NOTICE").is_file()

    # Kiểm tra khung phát đối chiếu và nút tua trong index.html
    ui_html = (root / "sir" / "static" / "index.html").read_text(encoding="utf-8")
    assert "comparePlayer" in ui_html and "peekBeforeBtn" in ui_html and "peekAfterBtn" in ui_html

    # Lập chỉ mục ở mật độ 2 fps (bước 500 ms -> 120 khung cho video 60 giây)
    enc = DeterministicBagEncoder(dim=64)
    frames_2fps = [FrameRecord("V01", i * 500, f"V01_{i * 500:07d}ms.jpg") for i in range(120)]
    vecs_2fps = enc.encode_texts(
        [
            "mở sổ xanh" if 10_000 <= fr.pts_ms < 14_000 else ("kẹp giấy vàng" if 16_000 <= fr.pts_ms < 20_000 else "bàn học")
            for fr in frames_2fps
        ]
    )
    idx_dir = build_index_atomic(
        tmp_path / "index" / "dev-2fps",
        version="dev-2fps",
        split="dev",
        encoder_id=enc.encoder_id,
        videos=[VideoRecord("V01", "playback/V01.mp4", 60_000, "SG_D1", "dev", "Tu quay", "sha")],
        frames=frames_2fps,
        frame_vectors=vecs_2fps,
        evidences=[RawEvidenceRecord("V01", "OCR", 24_000, 28_000, "LỊCH ÔN TẬP", conf=0.98)],
    )

    from sir.storage import IndexStore

    store = IndexStore.open(idx_dir, verify_hashes=True)
    try:
        assert store.manifest["counts"]["frames"] == 120

        labels = [
            QueryLabel(
                qid="D001",
                split="dev",
                kind="order",
                query="Mở sổ xanh rồi kẹp giấy vàng",
                answers=[
                    GroundTruthSpan(
                        vid="V01",
                        start_ms=10_000,
                        end_ms=20_000,
                        events_ms=[(10_000, 14_000), (16_000, 20_000)],
                    )
                ],
            ),
            QueryLabel(
                qid="D002",
                split="dev",
                kind="image",
                query="Cảnh đồ vật không có trong video để tạo ca sai mẫu",
                answers=[GroundTruthSpan(vid="V01", start_ms=42_000, end_ms=50_000)],
            ),
        ]

        # Đối chứng tiếng Việt trực tiếp vs bản dịch tiếng Anh
        cmp_res = compare_direct_vi_vs_translated_en(
            store,
            labels,
            {"D001": "open blue notebook then clip yellow paper", "D002": "missing scene"},
            enc,
        )
        assert cmp_res["evaluated_positive_queries"] == 2
        assert (
            cmp_res["direct_vietnamese_wins"] + cmp_res["translated_english_wins"] + cmp_res["ties"]
            == 2
        )

        # Sinh 3 bộ biến thể ngôn ngữ độc lập (không dấu, đổi từ gọi, đổi cấu trúc thứ tự)
        suites = generate_robustness_suites(labels)
        assert suites["no_diacritics"][0].query == "mo so xanh roi kep giay vang"
        assert "cuốn vở" in suites["lexical_paraphrase"][0].query
        assert len(suites["syntax_reordering"]) == 2  # Sau khi & Trước khi

        # Phân nhóm lỗi & xuất dải ảnh Contact Sheet PNG cho ca sai D002
        cfg_d1 = ExperimentConfig.from_yaml(root / "configs" / "D1.yaml")
        scores = [
            score_single_query(l, search_index(store, l.query, cfg_d1, image_encoder=enc, k=5))
            for l in labels
        ]
        assert classify_failure_case(labels[1], scores[1]) is not None
        err_cases = build_error_analysis_report(
            store, labels, scores, tmp_path / "data", tmp_path / "err_out"
        )
        assert len(err_cases) >= 1
        assert (tmp_path / "err_out" / str(err_cases[0]["contact_sheet"])).is_file()
    finally:
        store.close()


def test_self_recorded_pipeline_status_and_labeler_progress(tmp_path: Path) -> None:
    from scripts.run_self_recorded_pipeline import inspect_self_recorded_status

    root = Path(__file__).resolve().parent.parent
    st = inspect_self_recorded_status(root=root)
    assert st["anti_leakage_ok"] is True
    assert st["videos"]["dev_expected"] == 10
    assert st["videos"]["test_expected"] == 20
    assert st["labels"]["dev_expected"] == 48
    assert st["labels"]["test_expected"] == 72
    assert st["labels"]["relabel_48h_expected"] == 20

    app = create_labeler_app(project_root=root, data_root=tmp_path / "data", labels_dir=tmp_path / "labels")
    client = TestClient(app)
    r = client.get("/api/labeler/state?mode=dev")
    assert r.status_code == 200
    body = r.json()
    assert body["recording_progress"]["total_expected"] == 30
    assert body["recording_progress"]["dev_expected"] == 10
    assert body["recording_progress"]["test_expected"] == 20
    assert body["total_slots"] == 48

    # Kiểm tra API tải video vào data/raw/{vid} (không cần python-multipart)
    r_up = client.post("/api/labeler/upload/V01?filename=clip.mp4", content=b"fake-mp4-bytes")
    assert r_up.status_code == 200
    assert r_up.json()["vid"] == "V01"
    assert (tmp_path / "data" / "raw" / "V01.mp4").is_file()
    assert client.post("/api/labeler/upload/BAD99?filename=clip.mp4", content=b"x").status_code == 422
