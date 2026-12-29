"""Kiểm thử 3 pha mở rộng: Truy vấn ngược (ảnh/clip/giải thích), Song ngữ Việt–Anh và Mô tả 2 tầng."""

from __future__ import annotations

import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import pytest

from sir import describe as describe_mod
from sir.api import create_app
from sir.bilingual import (
    detect_query_language,
    extract_english_spoken_numbers,
    is_english_token,
    parse_english_ordered_clauses,
    translate_en_to_vi_offline,
)
from sir.contracts import DescribeVideoRequest, ExperimentConfig
from sir.diacritics import _editable_words
from sir.encoders import DeterministicBagEncoder
from sir.evaluate import load_labels_jsonl
from sir.search import search_index
from sir.storage import (
    FrameRecord,
    IndexStore,
    RawEvidenceRecord,
    ShotRecord,
    VideoRecord,
    build_index_atomic,
)
from sir.vietnamese import (
    extract_number_or_code_tokens,
    fold_vietnamese_ascii,
    infer_query_context_weights,
    parse_ordered_clauses,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_png_b64(rgb: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (64, 64), color=rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.fixture()
def multi_phase_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("sir.api._safe_bg_thumbs", lambda _: None)
    enc = DeterministicBagEncoder(dim=64)
    # Dựng 2 video có hình ảnh đặc trưng theo màu sắc (để test ảnh/clip) và bằng chứng ASR/OCR/CAPTION
    imgs_v1 = [Image.new("RGB", (32, 32), color=(20, 120, 220) if s < 10 else ((220, 40, 40) if s < 20 else (30, 200, 70))) for s in range(30)]
    imgs_v2 = [Image.new("RGB", (32, 32), color=(30, 200, 70) if s < 10 else ((220, 40, 40) if s < 20 else (20, 120, 220))) for s in range(30)]
    vecs_v1 = enc.encode_pil_images(imgs_v1)
    vecs_v2 = enc.encode_pil_images(imgs_v2)
    all_vecs = np.vstack([vecs_v1, vecs_v2]).astype(np.float32)

    frames = [FrameRecord("V01", s * 1000, f"V01_{s:04d}.jpg") for s in range(30)] + [
        FrameRecord("V02", s * 1000, f"V02_{s:04d}.jpg") for s in range(30)
    ]
    shots = [
        ShotRecord("V01", 0, 10_000),
        ShotRecord("V01", 10_000, 20_000),
        ShotRecord("V01", 20_000, 30_000),
        ShotRecord("V02", 0, 10_000),
        ShotRecord("V02", 10_000, 20_000),
        ShotRecord("V02", 20_000, 30_000),
    ]
    evidences = [
        RawEvidenceRecord("V01", "ASR", 2_000, 8_000, "Hướng dẫn rửa tay bằng xà phòng và nước sạch", lang="vi"),
        RawEvidenceRecord("V01", "OCR", 11_000, 16_000, "BƯU ĐIỆN TỈNH THANH HÓA SỐ 25", conf=0.96, bbox=[0.1, 0.2, 0.8, 0.35]),
        RawEvidenceRecord("V01", "CAPTION", 21_000, 26_000, "Cảnh tưởng tượng chứa mã 999 từ VLM", conf=0.8),
        RawEvidenceRecord("V02", "ASR", 12_000, 18_000, "Quan sát nhật thực hình lưỡi liềm trên bầu trời", lang="vi"),
    ]
    asr_vecs = enc.encode_texts([e.raw_text for e in evidences if e.kind == "ASR"])

    idx_dir = build_index_atomic(
        tmp_path / "index" / "phase3-test",
        version="phase3-test",
        split="dev",
        encoder_id=enc.encoder_id,
        videos=[
            VideoRecord("V01", "playback/V01.mp4", 30_000, "SG1", "dev", "CC BY", "sha1"),
            VideoRecord("V02", "playback/V02.mp4", 30_000, "SG2", "dev", "CC BY", "sha2"),
        ],
        frames=frames,
        frame_vectors=all_vecs,
        evidences=evidences,
        shots=shots,
        text_encoder_id=enc.model_id,
        asr_text_vectors=asr_vecs,
    )
    store = IndexStore.open(idx_dir, verify_hashes=True)
    app = create_app(
        index_dir=idx_dir,
        data_root=tmp_path / "data",
        project_root=ROOT,
        image_encoder=enc,
        text_encoder=enc,
    )
    yield {"tmp_path": tmp_path, "idx_dir": idx_dir, "store": store, "enc": enc, "app": app}
    store.close()
    if app.state.runtime.store is not None:
        app.state.runtime.store.close()


# --- PHA 1: TRUY VẤN NGƯỢC ---

def test_reverse_image_composed_clip_and_segment_explanation(multi_phase_env, monkeypatch: pytest.MonkeyPatch) -> None:
    tmp_path = multi_phase_env["tmp_path"]
    monkeypatch.setenv("SIR_MEDIA_CACHE_DIR", str(tmp_path / "ext_cache"))
    client = TestClient(multi_phase_env["app"])

    # 1. Tìm bằng ảnh ngoài màu xanh lam -> khớp V01 [0, 10s) hoặc V02 [20, 30s) và kẹp ranh giới cảnh
    blue_b64 = _make_png_b64((20, 120, 220))
    r_img = client.post("/api/search/by-image", json={"image_base64": blue_b64, "k": 3})
    assert r_img.status_code == 200
    b_img = r_img.json()
    assert b_img["status"] == "ok"
    assert b_img["config_id"] == "REVERSE_IMAGE"
    assert b_img["hits"][0]["channel_votes"][0]["channel"] == "IMAGE_QUERY"
    assert len(b_img["hits"][0]["filmstrip"]) >= 2

    # 2. Tìm kết hợp Ảnh + Chữ (Composed Retrieval) + bổ trợ OCR
    red_b64 = _make_png_b64((220, 40, 40))
    r_comp = client.post(
        "/api/search/by-image",
        json={
            "image_base64": red_b64,
            "text_modifier": "bưu điện thanh hóa",
            "ocr_text": "SỐ 25",
            "image_weight": 0.7,
            "k": 3,
        },
    )
    assert r_comp.status_code == 200
    b_comp = r_comp.json()
    assert b_comp["config_id"] == "REVERSE_COMPOSED"
    assert b_comp["hits"][0]["vid"] == "V01"
    assert 8_000 <= b_comp["hits"][0]["start_ms"] <= 16_000

    # 3. Tìm bằng clip ngắn có bảo toàn thứ tự (Xanh lam -> Đỏ -> Xanh lá khớp V01 tốt hơn V02 bị đảo ngược)
    green_b64 = _make_png_b64((30, 200, 70))
    r_clip = client.post(
        "/api/search/by-clip",
        json={"frames_base64": [blue_b64, red_b64, green_b64], "exclude_self": False, "k": 3},
    )
    assert r_clip.status_code == 200
    b_clip = r_clip.json()
    assert b_clip["status"] == "ok"
    assert b_clip["config_id"] == "REVERSE_CLIP"
    assert b_clip["hits"][0]["vid"] == "V01"
    a0, a1, a2 = b_clip["hits"][0]["anchors_ms"]
    assert a0 < a1 < a2

    # Clip nội bộ với exclude_self=True
    r_internal = client.post(
        "/api/search/by-clip",
        json={"vid": "V01", "start_ms": 10_000, "end_ms": 18_000, "exclude_self": True, "k": 3},
    )
    assert r_internal.status_code == 200
    assert r_internal.json()["hits"][0]["vid"] == "V02"

    # 4. Nâng cấp /api/refine với anchor_image_base64
    r_ref = client.post(
        "/api/refine",
        json={
            "base_query": "rửa tay",
            "anchor_image_base64": blue_b64,
            "image_weight": 0.6,
            "k": 3,
        },
    )
    assert r_ref.status_code == 200

    # 5. Hồ sơ bằng chứng ngược (/api/explain-segment)
    r_exp = client.post(
        "/api/explain-segment",
        json={"vid": "V01", "start_ms": 0, "end_ms": 18_000, "similar_k": 4},
    )
    assert r_exp.status_code == 200
    exp = r_exp.json()
    assert exp["vid"] == "V01"
    assert len(exp["shots"]) == 2
    assert len(exp["asr_segments"]) == 1
    assert len(exp["ocr_lines"]) == 1
    assert len(exp["keywords"]) >= 3
    assert len(exp["suggested_queries"]) >= 2
    assert len(exp["similar_frames"]) >= 1

    # Payload lỗi trả 422
    assert client.post("/api/search/by-image", json={"image_base64": "not-valid-base64!!!"}).status_code == 422


# --- PHA 2: SONG NGỮ VIỆT–ANH ---

def test_bilingual_language_detection_diacritic_guard_ordering_and_numbers() -> None:
    assert detect_query_language("Hướng dẫn rửa tay bằng xà phòng") == "vi"
    assert detect_query_language("huong dan rua tay bang xa phong") == "vi"
    assert detect_query_language("washing hands with soap and water") == "en"
    assert detect_query_language("solar eclipse in the sky") == "en"
    assert detect_query_language("mở dashboard rồi bấm export") == "mixed"
    assert detect_query_language("mo dashboard roi bam export") == "mixed"

    # Đảm bảo 0/72 câu không dấu của Ext-VN-24 bị nhận nhầm thành tiếng Anh thuần 'en'
    ext24 = load_labels_jsonl(ROOT / "labels" / "ext_vn24_eval.jsonl")
    misclassified = [
        lbl.qid for lbl in ext24 if detect_query_language(fold_vietnamese_ascii(lbl.query)) == "en"
    ]
    assert misclassified == []

    # Bảo vệ từ tiếng Anh khỏi bộ thêm dấu Claví
    assert _editable_words("washing hands with soap and water") == []
    mixed_edit = [m.group(0) for m in _editable_words("mo dashboard roi bam export")]
    assert "dashboard" not in mixed_edit
    assert "export" not in mixed_edit
    assert "mo" in mixed_edit and "bam" in mixed_edit
    assert is_english_token("dashboard") and is_english_token("export")
    assert not is_english_token("buu") and not is_english_token("nguoi")

    # Tách mệnh đề thời gian tiếng Anh (đủ 5 mẫu)
    assert parse_ordered_clauses("After opening notebook, clip yellow paper") == [
        "opening notebook", "clip yellow paper"
    ]
    assert parse_ordered_clauses("Before clipping yellow paper, open blue notebook") == [
        "open blue notebook", "clipping yellow paper"
    ]
    assert parse_ordered_clauses("Open blue notebook before clipping yellow paper") == [
        "Open blue notebook", "clipping yellow paper"
    ]
    assert parse_ordered_clauses("Clip yellow paper after opening blue notebook") == [
        "opening blue notebook", "Clip yellow paper"
    ]
    assert parse_ordered_clauses("Open notebook then clip paper followed by closing it") == [
        "Open notebook", "clip paper", "closing it"
    ]
    assert parse_english_ordered_clauses("Mở sổ xanh rồi kẹp giấy vàng") is None

    # Số đếm tiếng Anh >= 10 và dấu hiệu CAIR song ngữ
    assert extract_english_spoken_numbers("twenty five and two hundred ten") == {"25", "210"}
    assert extract_english_spoken_numbers("one cat and five dogs") == set()
    assert "42" in extract_number_or_code_tokens("Card number forty-two on screen")
    assert infer_query_context_weights("The speaker explains climate change").alpha_asr > 2.0
    assert infer_query_context_weights("Banner showing license code on screen").alpha_ocr > 2.0
    assert "rửa tay" in translate_en_to_vi_offline("washing hands with soap")


def test_bilingual_search_and_caption_excluded_from_d1_number_gate(multi_phase_env) -> None:
    store: IndexStore = multi_phase_env["store"]
    enc = multi_phase_env["enc"]
    cfg_d1 = ExperimentConfig.from_yaml(ROOT / "configs" / "D1.yaml").model_copy(
        update={"use_learned_reranker": False, "min_rrf_score": 0.004, "min_peak_to_median_margin": 0.0}
    )

    # Truy vấn tiếng Anh kích hoạt cầu FTS5 ngoại tuyến -> tìm đúng V01 (rửa tay) và gắn query_language='en'
    en_resp = search_index(
        store, "washing hands with soap and water", cfg_d1, image_encoder=enc, text_encoder=enc
    )
    assert en_resp.query_language == "en"
    assert en_resp.diacritics_status == "skipped"
    assert en_resp.status == "ok"
    assert en_resp.hits[0].vid == "V01"

    # Kiểm soát ảo giác VLM: số "999" chỉ nằm trong CAPTION (không có trong ASR/OCR) phải bị cổng D1 từ chối
    cap_num_resp = search_index(
        store, 'Màn hình hiện mã số 999', cfg_d1, image_encoder=enc, text_encoder=enc
    )
    assert cap_num_resp.status == "no_match"
    assert cap_num_resp.diagnostic_reason == "missing_number_token"


# --- PHA 3: SINH MÔ TẢ 2 TẦNG & KẾT NỐI VLM CỤC BỘ ---

def test_two_tier_video_description_extractive_cache_and_mock_vlm(
    multi_phase_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path = multi_phase_env["tmp_path"]
    monkeypatch.setenv("SIR_MEDIA_CACHE_DIR", str(tmp_path / "ext_cache"))
    client = TestClient(multi_phase_env["app"])

    # 1. Chế độ extractive chạy không cần VLM, sinh đủ cảnh + chương + tóm tắt và lưu đệm SQLite phụ
    r1 = client.post("/api/describe/V01", json={"mode": "extractive"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["vid"] == "V01"
    assert d1["mode_used"] == "extractive"
    assert d1["cached"] is False
    assert len(d1["scenes"]) >= 2
    assert len(d1["chapters"]) >= 1
    assert "BƯU ĐIỆN" in " ".join(s["ocr_text"] for s in d1["scenes"])

    # Gọi lại lần 2 qua GET -> trả ngay từ bộ đệm (cached=True)
    r2 = client.get("/api/describe/V01?mode=extractive")
    assert r2.status_code == 200
    assert r2.json()["cached"] is True

    # 2. Chế độ VLM cục bộ (mock HTTP để kiểm tra cả contact sheet PNG + JSON có cấu trúc + tóm tắt tầng 2)
    seen_calls: list[bool] = []

    def _fake_vlm(endpoint: str, model: str, prompt: str, *, image_b64: str | None = None, timeout: int = 90):
        seen_calls.append(image_b64 is not None)
        if image_b64 is not None:
            return {
                "caption_vi": "Cảnh hướng dẫn rửa tay và biển hiệu bưu điện",
                "caption_en": "Hand washing guide and post office sign",
                "actions": ["rửa tay", "hiện biển hiệu"],
                "entities": ["Bưu điện Thanh Hóa"],
            }
        return {
            "summary_vi": "Tóm tắt VLM toàn video V01 về hướng dẫn và dịch vụ bưu điện.",
            "summary_en": "VLM summary of V01 covering hand washing and postal services.",
        }

    monkeypatch.setattr(describe_mod, "_call_local_vlm_http", _fake_vlm)
    r_vlm = client.post(
        "/api/describe/V01",
        json={"mode": "vlm", "vlm_endpoint": "http://127.0.0.1:11434/api/chat", "vlm_model": "qwen2.5vl:3b"},
    )
    assert r_vlm.status_code == 200
    dv = r_vlm.json()
    assert dv["mode_used"] == "vlm"
    assert dv["model_used"] == "qwen2.5vl:3b"
    assert any(seen_calls) and (False in seen_calls)  # Gọi cả tầng 1 (có ảnh) và tầng 2 (text-only)
    assert "Tóm tắt VLM" in dv["summary_vi"]

    # 3. Khi VLM tắt: mode="vlm" trả 503 rõ ràng; mode="auto" tự rơi an toàn về extractive
    def _down_vlm(*args, **kwargs):
        raise ConnectionRefusedError("Ollama offline")

    monkeypatch.setattr(describe_mod, "_call_local_vlm_http", _down_vlm)
    r_fail = client.post(
        "/api/describe/V02",
        json={"mode": "vlm", "vlm_endpoint": "http://127.0.0.1:11434/api/chat", "force_refresh": True},
    )
    assert r_fail.status_code == 503

    r_auto = client.post(
        "/api/describe/V02",
        json={"mode": "auto", "vlm_endpoint": "http://127.0.0.1:11434/api/chat", "force_refresh": True},
    )
    assert r_auto.status_code == 200
    assert r_auto.json()["mode_used"] == "extractive"


def test_random_rounds_api_and_language_filtering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIR_MEDIA_CACHE_DIR", str(tmp_path / "ext_cache"))
    monkeypatch.setattr("sir.api._safe_bg_thumbs", lambda _: None)
    enc = DeterministicBagEncoder(dim=64)
    frames = (
        [FrameRecord("V01", s * 1000, f"V01_{s:04d}.jpg") for s in range(20)]
        + [FrameRecord("V02", s * 1000, f"V02_{s:04d}.jpg") for s in range(20)]
        + [FrameRecord("EN01", s * 1000, f"EN01_{s:04d}.jpg") for s in range(20)]
    )
    vecs = enc.encode_texts(["video frame"] * len(frames))
    shots = [
        ShotRecord("V01", 0, 10_000), ShotRecord("V01", 10_000, 20_000),
        ShotRecord("V02", 0, 10_000), ShotRecord("V02", 10_000, 20_000),
        ShotRecord("EN01", 0, 10_000), ShotRecord("EN01", 10_000, 20_000),
    ]
    evidences = [
        RawEvidenceRecord("V01", "ASR", 1_000, 7_000, "Hướng dẫn rửa tay bằng xà phòng sạch sẽ", lang="vi"),
        RawEvidenceRecord("V01", "ASR", 11_000, 17_000, "Cấp đổi giấy phép lái xe qua bưu điện", lang="vi"),
        RawEvidenceRecord("V02", "ASR", 2_000, 8_000, "Quan sát hiện tượng nhật thực trên bầu trời", lang="vi"),
        RawEvidenceRecord("EN01", "ASR", 1_000, 8_000, "Getting more people into fewer cars in cities", lang="en"),
        RawEvidenceRecord("EN01", "ASR", 11_000, 18_000, "Building schools with the local community", lang="en"),
    ]
    asr_vecs = enc.encode_texts([e.raw_text for e in evidences])
    idx_dir = build_index_atomic(
        tmp_path / "index" / "rand-test",
        version="rand-test",
        split="dev",
        encoder_id=enc.encoder_id,
        videos=[
            VideoRecord("V01", "playback/V01.mp4", 20_000, "SG_VI_1", "dev", "CC BY", "s1"),
            VideoRecord("V02", "playback/V02.mp4", 20_000, "SG_VI_2", "dev", "CC BY", "s2"),
            VideoRecord("EN01", "playback/EN01.mp4", 20_000, "SG_EN_1", "dev", "CC BY", "s3"),
        ],
        frames=frames,
        frame_vectors=vecs,
        evidences=evidences,
        shots=shots,
        text_encoder_id=enc.model_id,
        asr_text_vectors=asr_vecs,
    )
    app = create_app(
        index_dir=idx_dir,
        data_root=tmp_path / "data",
        project_root=ROOT,
        image_encoder=enc,
        text_encoder=enc,
    )
    try:
        client = TestClient(app)
        # 1. Chế độ trộn song ngữ all + seed cố định lặp lại giống hệt nhau
        r1 = client.post("/api/random-rounds", json={"rounds": 6, "language": "all", "mode": "search", "seed": 42})
        r2 = client.post("/api/random-rounds", json={"rounds": 6, "language": "all", "mode": "search", "seed": 42})
        assert r1.status_code == 200 and r2.status_code == 200
        d1, d2 = r1.json(), r2.json()
        assert d1 == d2
        assert d1["available_vi_videos"] == 2
        assert d1["available_en_videos"] == 1
        assert d1["total_rounds"] == 6
        langs_seen = {it["video_lang"] for it in d1["items"]}
        assert langs_seen == {"vi", "en"}
        for a, b in zip(d1["items"], d1["items"][1:]):
            assert a["vid"] != b["vid"]

        # 2. Lọc riêng video tiếng Anh
        r_en = client.post("/api/random-rounds", json={"rounds": 3, "language": "en", "mode": "search", "seed": 7})
        assert r_en.status_code == 200
        d_en = r_en.json()
        assert len(d_en["items"]) == 3
        assert all(it["video_lang"] == "en" and it["vid"] == "EN01" for it in d_en["items"])

        # 3. Lọc riêng video tiếng Việt ở chế độ clips
        r_vi = client.post("/api/random-rounds", json={"rounds": 4, "language": "vi", "mode": "clips", "seed": 9})
        assert r_vi.status_code == 200
        assert all(it["video_lang"] == "vi" and it["vid"] in {"V01", "V02"} for it in r_vi.json()["items"])

        # 4. Ngẫu nhiên không seed cho kết quả khác nhau giữa nhiều lượt gọi
        unseeded_orders = {
            tuple((it["vid"], it["start_ms"]) for it in client.post("/api/random-rounds", json={"rounds": 6, "mode": "clips"}).json()["items"])
            for _ in range(8)
        }
        assert len(unseeded_orders) >= 2

        # 5. Config không tồn tại -> 422
        assert client.post("/api/random-rounds", json={"config_id": "INVALID_CFG"}).status_code == 422
    finally:
        if app.state.runtime.store is not None:
            app.state.runtime.store.close()


def test_bilingual_vi_en_index_labels_and_drive_manifest_integrity() -> None:
    import csv
    from contextlib import closing
    from sir.drive_media import DriveMediaManifest

    with (ROOT / "data" / "bilingual_vi_en.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    en_rows = [r for r in rows if r["vid"].startswith("EN")]
    vi_rows = [r for r in rows if r["vid"].startswith("EXT")]
    assert len(vi_rows) == 24 and len(en_rows) == 6

    # Kiểm tra manifest Google Drive phủ đủ cả 30 video (24 Việt + 6 Anh)
    manifest = DriveMediaManifest.load(ROOT / "configs" / "drive_media.json")
    for r in rows:
        spec = manifest.videos[r["vid"]]
        assert spec.sha256 == r["sha256"]
        assert spec.size_bytes > 0

    # Kiểm tra toàn vẹn chỉ mục song ngữ index/bilingual-vi-en (SHA-256 + lang='en' + bộ nhãn 24 câu)
    store = IndexStore.open(ROOT / "index" / "bilingual-vi-en", verify_hashes=True)
    try:
        assert len(store.videos) == 30
        assert store.manifest.get("text_encoder_id") == "intfloat/multilingual-e5-base"
        with closing(store.connect_ro()) as conn:
            en_asr = conn.execute(
                "SELECT COUNT(*) FROM evidence WHERE kind='ASR' AND lang='en'"
            ).fetchone()[0]
            vi_asr = conn.execute(
                "SELECT COUNT(*) FROM evidence WHERE kind='ASR' AND lang='vi'"
            ).fetchone()[0]
            assert en_asr >= 60 and vi_asr >= 300
            assert not conn.execute(
                "SELECT 1 FROM evidence JOIN videos USING(vid) WHERE end_ms > duration_ms"
            ).fetchone()

        labels = load_labels_jsonl(ROOT / "labels" / "bilingual_vi_en_eval.jsonl")
        assert len(labels) == 24
        for lbl in labels:
            assert lbl.split == "ext"
            for ans in lbl.answers:
                assert ans.end_ms <= store.videos[ans.vid].duration_ms
                if lbl.kind == "order":
                    assert ans.events_ms[0][1] <= ans.events_ms[1][0]
    finally:
        store.close()


def test_bidirectional_video_upload_describe_and_description_to_video(
    multi_phase_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp_path = multi_phase_env["tmp_path"]
    monkeypatch.setenv("SIR_MEDIA_CACHE_DIR", str(tmp_path / "ext_cache"))
    client = TestClient(multi_phase_env["app"])

    # 1. Chiều Video -> Mô tả cho tệp video tải lên (chuỗi khung hình base64)
    blue_b64 = _make_png_b64((20, 120, 220))
    red_b64 = _make_png_b64((220, 40, 40))
    green_b64 = _make_png_b64((30, 200, 70))
    r_up = client.post(
        "/api/describe/upload",
        json={
            "frames_base64": [blue_b64, red_b64, green_b64],
            "filename": "clip_mau.mp4",
            "duration_ms": 9000,
            "mode": "extractive",
            "k": 3,
        },
    )
    assert r_up.status_code == 200
    up = r_up.json()
    assert up["filename"] == "clip_mau.mp4"
    assert up["frame_count"] == 3
    assert up["mode_used"] == "extractive"
    assert len(up["detected_tags_vi"]) == 3 and len(up["detected_tags_en"]) == 3
    assert len(up["frame_notes"]) == 3
    assert len(up["matching_hits"]) >= 1
    assert up["matching_hits"][0]["vid"] == "V01"
    assert up["suggested_search_query"]

    # 2. Chiều Mô tả -> Video cho đoạn mô tả nhiều câu kèm tiền tố boilerplate
    r_d2v = client.post(
        "/api/search/by-description",
        json={
            "description": (
                'Video V01 dài 00:30. Trên hình hiển thị: "BƯU ĐIỆN TỈNH THANH HÓA SỐ 25". '
                "Lời thoại: Hướng dẫn rửa tay bằng xà phòng và nước sạch."
            ),
            "k": 3,
        },
    )
    assert r_d2v.status_code == 200
    d2v = r_d2v.json()
    assert d2v["status"] == "ok"
    assert d2v["config_id"] == "DESC_TO_VIDEO"
    assert d2v["hits"][0]["vid"] == "V01"

    # 3. Vòng khép kín: lấy mô tả từ /api/describe/V02 rồi tìm ngược lại bằng /api/search/by-description
    r_v2 = client.post("/api/describe/V02", json={"mode": "extractive"})
    assert r_v2.status_code == 200
    v2_desc = r_v2.json()["scenes"][1]["caption_vi"]
    r_back = client.post("/api/search/by-description", json={"description": v2_desc, "k": 3})
    assert r_back.status_code == 200
    assert r_back.json()["hits"][0]["vid"] == "V02"

    # 4. Payload lỗi -> 422
    assert client.post("/api/describe/upload", json={"frames_base64": []}).status_code == 422
    assert client.post("/api/search/by-description", json={"description": " "}).status_code == 422
