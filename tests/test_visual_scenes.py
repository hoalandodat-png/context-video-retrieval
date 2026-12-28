"""Chuỗi cảnh về cùng một hoạt động, độc lập với các video và câu hỏi khảo sát."""

from pathlib import Path

import numpy as np
import pytest

from sir.contracts import ExperimentConfig
from sir.search import search_index
from sir.storage import FrameRecord, IndexStore, RawEvidenceRecord, ShotRecord, VideoRecord, build_index_atomic
from sir.visual_scenes import VisualScene, visual_scenes


def _scenes(scores, captions=None, shots=None):
    frames = [(i, 1000 * i, f"{i}.jpg") for i in reversed(range(len(scores)))]
    return visual_scenes(
        shots or [(i, i + 4000) for i in range(0, 1000 * len(scores), 4000)],
        frames, dict(enumerate(scores)), captions or {}, floor=0.3, strong=0.8, window_ms=8000,
    )


def test_visual_majority_resists_a_cut_frame_and_stops_at_unrelated_shot():
    scores = [0.04] * 4 + [0.85, 0.9, 0.88, 0.05] * 3 + [0.9, 0.2, 0.2, 0.2]
    assert _scenes(scores) == [VisualScene(4000, 16000)]
    assert not _scenes([0.9, 0.9, 0.1, 0.1] * 3)
    assert not _scenes([0.98] * 28)  # Cảnh kéo dài quá mức giới hạn.
    assert not _scenes([0.9] * 16, shots=[(0, 4000), (4000, 8000), (12000, 16000)])


def test_continuous_ocr_needs_two_shared_phrases_and_relevant_frames():
    a = [(0, 6000), (5500, 12000)]
    b = [(0, 3000), (4000, 8000), (9000, 12000)]
    captions = {"hoc_sinh": a, "bong_ro": b}
    assert _scenes([0.5] * 12, captions) == [VisualScene(0, 12000, frozenset(captions))]
    assert not _scenes([0.5] * 12, {"hoc_sinh": a})
    assert not _scenes([0.5] * 4 + [0.05] * 4 + [0.5] * 4, captions)
    assert not _scenes([0.5] * 12, {"hoc_sinh": a, "bong_ro": [(0, 1200)] * 6 + [(4000, 12000)]})
    assert not _scenes([0.5] * 12, {"a_b": a, "c_d": [(0, 8000)], "e_f": [(4000, 12000)]})


@pytest.fixture()
def sports_index(tmp_path: Path):
    # Một khung xuất sắc ở giây 50 cạnh tranh với nhiều cảnh vừa khớp có chú thích.
    similarity = np.full(72, 0.02, dtype=np.float32)
    similarity[8:24] = 0.62
    similarity[50] = 0.99
    vectors = np.stack((similarity, np.sqrt(1 - similarity**2)), axis=1)
    bounds = [0, 8, 12, 16, 20, 24, 48, 56, 72]
    idx = build_index_atomic(
        tmp_path / "sports", version="sports", split="dev", encoder_id="mock/sports",
        videos=[VideoRecord("SPORT", "s.mp4", 72000, "S", "dev", "Tự quay", "sha")],
        frames=[FrameRecord("SPORT", 1000 * i, f"{i}.jpg") for i in range(72)],
        frame_vectors=vectors,
        shots=[ShotRecord("SPORT", a * 1000, b * 1000) for a, b in zip(bounds, bounds[1:])],
        evidences=[RawEvidenceRecord("SPORT", "OCR", 8000, 24000, s) for s in ("HỌC SINH", "BÓNG RỔ")],
    )
    store = IndexStore.open(idx)
    try:
        yield store
    finally:
        store.close()


@pytest.mark.parametrize("query", [
    "Nhóm học sinh chạy ngoài sân trường chuyền bóng rổ cho bạn",
    "nhom hoc sinh chay ngoai san truong chuyen bong ro cho ban",
])
def test_multishot_ranking_with_real_index_and_channel_controls(sports_index, query):
    cfg = ExperimentConfig(
        config_id="SC", enable_asr=False, adaptive_query_weights=True, enable_boundary_refine=True,
        alpha_image=2.0, alpha_ocr=1.0, group_visual_shots=True,
    )

    def run(**changes):
        return search_index(
            sports_index, query, cfg.model_copy(update=changes),
            override_qvec=np.array([1.0, 0.0], dtype=np.float32),
        ).hits

    hits = run()
    top = hits[0]
    assert (top.start_ms, top.end_ms) == (8000, 24000)
    assert top.start_ms <= top.anchors_ms[0] < top.end_ms
    assert sum(v.channel == "SCENE_OCR" for v in top.channel_votes) == 1
    assert sum(v.rrf_score for v in top.channel_votes) == pytest.approx(top.score, abs=3e-5)
    assert len({h.anchor_frame_id for h in hits}) == len(hits)
    for switch in ("group_visual_shots", "enable_ocr", "clamp_shot_boundaries", "enable_boundary_refine"):
        control = run(**{switch: False})
        assert control[0].anchors_ms == [50000]
        assert all(v.channel != "SCENE_OCR" for h in control for v in h.channel_votes)
