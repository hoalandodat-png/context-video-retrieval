"""Kiểm thử tích hợp toàn luồng: Lưu trữ nguyên tử, Cách ly nhãn, Halo ±4s, Hybrid ASR, DANTE DP, Shot Clamp & FastAPI 206/416."""

from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from sir.api import create_app
from sir.check import CanaryCheckSpec, run_canary_checks
from sir.contact_sheet import render_contact_sheet
from sir.contracts import ExperimentConfig
from sir.encoders import DeterministicBagEncoder
from sir.ingest import assert_not_in_labels_dir, build_ffmpeg_playback_cmd, parse_showinfo_pts_ms
from sir.search import search_index
from sir.storage import (
    FrameRecord,
    IndexIntegrityError,
    IndexStore,
    RawEvidenceRecord,
    ShotRecord,
    VideoRecord,
    build_index_atomic,
)


@pytest.fixture()
def synthetic_env(tmp_path: Path):
    enc = DeterministicBagEncoder(dim=64)
    data_root = tmp_path / "data"
    (data_root / "playback").mkdir(parents=True)
    # Tạo tệp MP4 giả lập 4.096 bytes để kiểm thử HTTP Byte-Range 206 và 416
    mp4_v01 = data_root / "playback" / "V01.mp4"
    mp4_v01.write_bytes(b"FAKE_MP4_HEADER_" + bytes(range(256)) * 16)

    videos = [
        VideoRecord("V01", "playback/V01.mp4", 60_000, "SG_DEV_1", "dev", "Tu quay", "sha_v01"),
        VideoRecord("V02", "playback/V02.mp4", 60_000, "SG_DEV_2", "dev", "Tu quay", "sha_v02"),
    ]

    frames: list[FrameRecord] = []
    frame_Captions: list[str] = []
    for vid in ("V01", "V02"):
        for sec in range(60):
            pts = sec * 1000
            frames.append(FrameRecord(vid=vid, pts_ms=pts, thumb_rel=f"{vid}_{sec:04d}.jpg"))
            if vid == "V01" and 34 <= sec < 38:
                frame_Captions.append("mở sổ xanh trên bàn học")
            elif vid == "V01" and 41 <= sec < 46:
                frame_Captions.append("kẹp tờ giấy vàng vào sổ")
            elif vid == "V01" and 49 <= sec < 53:
                frame_Captions.append("đóng sổ xanh cất lên kệ")
            elif vid == "V02" and 20 <= sec < 26:
                frame_Captions.append("rót nước trà đào vào cốc thủy tinh")
            else:
                frame_Captions.append("khung cảnh nền tĩnh trong phòng")

    frame_vecs = enc.encode_texts(frame_Captions)

    # Cảnh cắt cứng (PySceneDetect) trên V02 tại đúng giây 26 (26.000 ms)
    shots = [
        ShotRecord("V01", 0, 60_000),
        ShotRecord("V02", 0, 26_000),
        ShotRecord("V02", 26_000, 60_000),
    ]

    evidences = [
        # ASR trên V01 dùng để test Hybrid Semantic ASR (diễn đạt lại không trùng từ khóa!)
        RawEvidenceRecord("V01", "ASR", 4_000, 9_000, "học phí kỳ này đã đóng xong"),
        # Đồng tham chiếu / chỉ xuất qua vành đai ngữ cảnh ±4s trên V02:
        # Thẻ OCR "CÂY HƯƠNG THẢO" hiện ở [10s, 11.5s), ngay sau đó ở [13s, 16s) lời thoại nói "Cây này vừa chuyển chỗ"
        RawEvidenceRecord("V02", "OCR", 10_000, 11_500, "CÂY HƯƠNG THẢO", conf=0.95, bbox=[0.1, 0.1, 0.4, 0.2]),
        RawEvidenceRecord("V02", "ASR", 13_000, 16_000, "cây này vừa chuyển chỗ"),
        # Thẻ mã số "ĐỀ SỐ 12" trên V01 lúc [12s, 15s) để kiểm thử lọc câu âm đổi số ("ĐỀ SỐ 15")
        RawEvidenceRecord("V01", "OCR", 12_000, 15_000, "ĐỀ SỐ 12", conf=0.96, bbox=[0.2, 0.2, 0.5, 0.3]),
    ]
    # Thêm 6 dòng watermark logo tĩnh (> 60% số dòng OCR của V01) -> phải bị lọc bỏ tự động!
    for sec_wm in (2, 10, 20, 30, 40, 50):
        evidences.append(
            RawEvidenceRecord("V01", "OCR", sec_wm * 1000, sec_wm * 1000 + 1000, "LOGO_KENH_CO_DINH", conf=0.99)
        )

    asr_texts = [e.raw_text for e in evidences if e.kind == "ASR"]
    asr_vecs = enc.encode_texts(asr_texts)

    idx_dir = build_index_atomic(
        tmp_path / "index" / "dev-v1",
        version="dev-v1",
        split="dev",
        encoder_id=enc.encoder_id,
        videos=videos,
        frames=frames,
        frame_vectors=frame_vecs,
        evidences=evidences,
        shots=shots,
        text_encoder_id=enc.model_id,
        asr_text_vectors=asr_vecs,
    )
    store = IndexStore.open(idx_dir, verify_hashes=True)
    return {"tmp_path": tmp_path, "data_root": data_root, "idx_dir": idx_dir, "store": store, "enc": enc}


def test_anti_leakage_guards_and_ffmpeg_helpers(tmp_path: Path) -> None:
    secret_label = tmp_path / "labels" / "test.jsonl"
    secret_label.parent.mkdir(parents=True)
    secret_label.write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError):
        assert_not_in_labels_dir(secret_label, project_root=tmp_path)

    cmd = build_ffmpeg_playback_cmd(Path("in.mp4"), Path("out.mp4"))
    assert "-g" in cmd and "30" in cmd and "+faststart" in cmd
    pts = parse_showinfo_pts_ms("[Parsed_showinfo_1] n:0 pts:0 pts_time:0.000\n[Parsed_showinfo_1] n:1 pts_time:1.001")
    assert pts == [0, 1001]


def test_watermark_filtered_and_canary_gate(synthetic_env) -> None:
    store: IndexStore = synthetic_env["store"]
    enc = synthetic_env["enc"]

    # Watermark xuất hiện 6/7 đoạn OCR (> 60%) của V01 phải bị loại sạch khỏi FTS5
    cfg_ocr = ExperimentConfig(config_id="A3", enable_image=False, enable_asr=False, enable_ocr=True)
    wm_resp = search_index(store, "LOGO_KENH_CO_DINH", cfg_ocr, image_encoder=enc)
    assert wm_resp.status == "no_match"

    # Canary từng nhánh đều xanh
    canaries = [
        CanaryCheckSpec("image", "mở sổ xanh trên bàn học", "V01", 30_000, 42_000),
        CanaryCheckSpec("asr", "cây này vừa chuyển chỗ", "V02", 8_000, 20_000),
        CanaryCheckSpec("ocr", "ĐỀ SỐ 12", "V01", 8_000, 20_000),
    ]
    msgs = run_canary_checks(store, canaries, image_encoder=enc)
    assert len(msgs) == 3

    # Nếu câu canary nhánh OCR sai -> chặn ngay bằng IndexIntegrityError
    with pytest.raises(IndexIntegrityError):
        run_canary_checks(
            store,
            [CanaryCheckSpec("ocr", "CHU_KHONG_TON_TAI_XYZ", "V01", 0, 60_000)],
            image_encoder=enc,
        )


def test_contextual_halo_hybrid_asr_dante_dp_and_negative_rejection(synthetic_env) -> None:
    store: IndexStore = synthetic_env["store"]
    enc = synthetic_env["enc"]

    # 1. Vành đai ngữ cảnh ±4s nối thẻ OCR "CÂY HƯƠNG THẢO" [10s, 11.5s) với câu thoại chỉ xuất "cây này vừa chuyển chỗ" [13s, 16s)
    cfg_halo = ExperimentConfig(
        config_id="B1_HALO",
        enable_image=False,
        enable_asr=True,
        enable_ocr=True,
        halo_ms=4000,
        halo_weight=0.35,
    )
    halo_resp = search_index(store, "cây hương thảo vừa chuyển chỗ", cfg_halo)
    assert halo_resp.status == "ok"
    assert halo_resp.hits[0].vid == "V02"
    assert 8_000 <= halo_resp.hits[0].start_ms <= 12_000

    # 2. Nhúng ngữ nghĩa lời nói: câu diễn đạt lại không trùng từ khóa BM25 ("tiền thanh toán hoàn tất"
    # khớp với câu thoại "học phí kỳ này đã đóng xong")
    cfg_pure_bm25 = ExperimentConfig(
        config_id="A2", enable_image=False, enable_asr=True, enable_ocr=False, enable_hybrid_asr=False
    )
    bm25_miss = search_index(store, "tiền thanh toán hoàn tất", cfg_pure_bm25, text_encoder=enc)
    assert bm25_miss.status == "no_match"

    cfg_hybrid_asr = ExperimentConfig(
        config_id="A2_HYBRID", enable_image=False, enable_asr=True, enable_ocr=False, enable_hybrid_asr=True
    )
    hybrid_hit = search_index(store, "tiền thanh toán hoàn tất", cfg_hybrid_asr, text_encoder=enc)
    assert hybrid_hit.status == "ok"
    assert hybrid_hit.hits[0].vid == "V01"

    # 3. DANTE DP cho câu thuận 2 vế, câu đảo ngược (trả excluded_by_ordering), và chuỗi k = 3 sự kiện!
    cfg_d1 = ExperimentConfig(
        config_id="D1",
        enable_image=True,
        enable_asr=True,
        enable_ocr=True,
        enable_hybrid_asr=True,
        adaptive_query_weights=True,
        enable_temporal_dp=True,
        enable_boundary_refine=True,
        clamp_shot_boundaries=True,
        enable_rejection=True,
        min_rrf_score=0.005,
        min_peak_to_median_margin=0.0,
    )
    fwd_resp = search_index(
        store, "Mở sổ xanh trên bàn học rồi kẹp tờ giấy vàng vào sổ", cfg_d1, image_encoder=enc, text_encoder=enc
    )
    assert fwd_resp.status == "ok"
    top = fwd_resp.hits[0]
    assert top.vid == "V01"
    assert len(top.anchors_ms) == 2
    assert top.start_ms <= top.anchors_ms[0] < top.anchors_ms[1] < top.end_ms

    rev_resp = search_index(
        store,
        "Kẹp tờ giấy vàng vào sổ trước khi mở sổ xanh trên bàn học",
        cfg_d1,
        image_encoder=enc,
        text_encoder=enc,
    )
    assert rev_resp.status == "no_match"
    assert rev_resp.diagnostic_reason == "excluded_by_ordering"

    chain3_resp = search_index(
        store,
        "Mở sổ xanh trên bàn học rồi kẹp tờ giấy vàng vào sổ sau đó đóng sổ xanh cất lên kệ",
        cfg_d1,
        image_encoder=enc,
        text_encoder=enc,
    )
    assert chain3_resp.status == "ok"
    assert len(chain3_resp.hits[0].anchors_ms) == 3
    a1, a2, a3 = chain3_resp.hits[0].anchors_ms
    assert a1 < a2 < a3

    # 4. Kẹp biên chuyển cảnh PySceneDetect trên V02 (vết cắt tại 26.000 ms không cho C2 loang qua 26.000 ms!)
    shot_resp = search_index(
        store, "rót nước trà đào vào cốc thủy tinh", cfg_d1, image_encoder=enc, text_encoder=enc
    )
    assert shot_resp.status == "ok"
    assert shot_resp.hits[0].vid == "V02"
    assert shot_resp.hits[0].end_ms <= 26_000

    # 5. Từ chối câu âm đổi một con số trên thẻ chữ ("ĐỀ SỐ 15" khi kho chỉ có "ĐỀ SỐ 12")
    num_neg = search_index(store, 'Tìm đoạn hiện thẻ "ĐỀ SỐ 15"', cfg_d1, image_encoder=enc, text_encoder=enc)
    assert num_neg.status == "no_match"
    assert num_neg.diagnostic_reason == "missing_number_token"

    # 6. Truy vấn đa sự kiện CHÉO KÊNH (Vế 1 qua OCR "ĐỀ SỐ 12" lúc ~13.5s -> Vế 2 qua Hình ảnh "mở sổ xanh" lúc 34s)
    cross_modal = search_index(
        store,
        'Hiện thẻ "ĐỀ SỐ 12" rồi mở sổ xanh trên bàn học',
        cfg_d1,
        image_encoder=enc,
        text_encoder=enc,
    )
    assert cross_modal.status == "ok"
    assert cross_modal.hits[0].vid == "V01"
    assert cross_modal.hits[0].anchors_ms[0] < cross_modal.hits[0].anchors_ms[1]

    # 7. Kiểm tra biên cứng khoảng cách hai hành động (b - a <= max_event_gap_ms đạt vs b - a > max_event_gap_ms bị loại!)
    # Sự kiện 1 kết thúc neo muộn nhất tại 36.000 ms (hoặc 37.000 ms), sự kiện 3 bắt đầu neo sớm nhất tại 49.000 ms
    far_pair = search_index(
        store,
        "Mở sổ xanh trên bàn học rồi đóng sổ xanh cất lên kệ",
        cfg_d1,
        image_encoder=enc,
        text_encoder=enc,
    )
    assert far_pair.status == "ok"
    # Tìm khoảng cách neo nhỏ nhất có thể giữa hai cụm sự kiện (12.000 ms: từ 37s tới 49s, hoặc 13.000 ms)
    # Kiểm chứng ngay tại ranh giới cứng `min_gap` (ĐẠT) vs `min_gap - 1` (LOẠI bởi excluded_by_ordering)
    min_gap = min(
        h.anchors_ms[1] - h.anchors_ms[0]
        for h in search_index(
            store,
            "Mở sổ xanh trên bàn học rồi đóng sổ xanh cất lên kệ",
            cfg_d1.model_copy(update={"dedup_tiou_threshold": 0.99}),
            image_encoder=enc,
            text_encoder=enc,
            k=20,
        ).hits
    )
    assert (
        search_index(
            store,
            "Mở sổ xanh trên bàn học rồi đóng sổ xanh cất lên kệ",
            cfg_d1.model_copy(update={"max_event_gap_ms": min_gap}),
            image_encoder=enc,
            text_encoder=enc,
        ).status
        == "ok"
    )
    tight_res = search_index(
        store,
        "Mở sổ xanh trên bàn học rồi đóng sổ xanh cất lên kệ",
        cfg_d1.model_copy(update={"max_event_gap_ms": min_gap - 1}),
        image_encoder=enc,
        text_encoder=enc,
    )
    assert tight_res.status == "no_match"
    assert tight_res.diagnostic_reason == "excluded_by_ordering"


def test_fastapi_endpoints_206_416_422_503_similar_and_refine(synthetic_env, tmp_path: Path) -> None:
    app = create_app(
        index_dir=synthetic_env["idx_dir"],
        data_root=synthetic_env["data_root"],
        image_encoder=synthetic_env["enc"],
        text_encoder=synthetic_env["enc"],
    )
    client = TestClient(app)

    # /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["index"] == "dev-v1"

    # /api/search hợp lệ (200) & câu rỗng (422)
    r_ok = client.post("/api/search", json={"query": "ĐỀ SỐ 12", "k": 3})
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["status"] == "ok"
    assert len(body["hits"][0]["filmstrip"]) >= 2

    r_422 = client.post("/api/search", json={"query": "   "})
    assert r_422.status_code == 422

    # /api/similar/{frame_id}
    fid = body["hits"][0]["anchor_frame_id"]
    r_sim = client.get(f"/api/similar/{fid}?k=4")
    assert r_sim.status_code == 200
    assert len(r_sim.json()) == 4

    # /api/refine (Rocchio feedback)
    r_ref = client.post(
        "/api/refine",
        json={
            "base_query": "sổ xanh trên bàn học",
            "followup_query": "lúc mở sổ",
            "positive_frame_ids": [35],
            "negative_frame_ids": [0],
            "k": 3,
        },
    )
    assert r_ref.status_code == 200
    assert r_ref.json()["status"] == "ok"

    # HTTP Byte-Range: 206 Partial Content và 416 Range Not Satisfiable
    r_206 = client.get("/media/V01", headers={"Range": "bytes=0-127"})
    assert r_206.status_code == 206
    assert r_206.headers["content-range"].startswith("bytes 0-127/")
    assert len(r_206.content) == 128

    r_416 = client.get("/media/V01", headers={"Range": "bytes=999999-1000100"})
    assert r_416.status_code == 416

    # HTTP 503 khi chỉ mục bị thiếu hoặc lệch phiên bản
    broken_app = create_app(index_dir=tmp_path / "missing_index_dir")
    broken_client = TestClient(broken_app)
    assert broken_client.get("/health").status_code == 503
    assert broken_client.post("/api/search", json={"query": "sổ xanh"}).status_code == 503

    # Contact sheet xuất PNG kiểm chứng lỗi
    sheet_png = render_contact_sheet(
        [(tmp_path / "no_img.jpg", 34_000, "Vế A"), (tmp_path / "no_img2.jpg", 42_000, "Vế B")],
        tmp_path / "error_case_01.png",
    )
    assert sheet_png.is_file() and sheet_png.stat().st_size > 200
