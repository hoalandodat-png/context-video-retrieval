"""Regression checks for the public corpus that don't load any ML models."""

from collections import Counter
from contextlib import closing
import csv
from pathlib import Path
import re
import subprocess

from fastapi.testclient import TestClient
import pytest

from scripts.build_public_vn_corpus import PUBLIC_VIETNAMESE_VIDEOS
from scripts.train_reranker import collect_candidate_pool_for_query
from sir import ingest
from sir.api import _resolve_default_index_and_data, create_app
from sir.contracts import ExperimentConfig
from sir.drive_media import DriveMediaManifest, extract_drive_id
from sir.encoders import DeterministicBagEncoder
from sir.evaluate import load_labels_jsonl
from sir.storage import FrameRecord, IndexStore, RawEvidenceRecord, VideoRecord, build_index_atomic


ROOT = Path(__file__).resolve().parents[1]


def test_drive_manifest_covers_ext_vn24():
    manifest = DriveMediaManifest.load(ROOT / "configs/drive_media.json")
    assert extract_drive_id(manifest.folder_url) == manifest.folder_id
    archive = manifest.thumbs_archive
    assert archive is not None and archive.filename == "ext_vn24_thumbs.zip"
    with (ROOT / "data/ext_vn24.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    specs = [archive]
    for row in rows:
        video = manifest.videos[row["vid"]]
        assert video.filename == Path(row["rel_path"]).name
        assert video.sha256 == row["sha256"]
        specs.append(video)
    assert len({spec.file_id for spec in specs}) == len(specs)
    for spec in specs:
        assert extract_drive_id(spec.web_url) == spec.file_id != manifest.folder_id
        assert spec.size_bytes > 0
        assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256)


def test_ext_vn24_corpus_and_query_split():
    with (ROOT / "data/ext_vn24.csv").open(encoding="utf-8-sig") as f:
        videos = list(csv.DictReader(f))
    assert len(videos) == len(PUBLIC_VIETNAMESE_VIDEOS) == 24
    assert len({v["sha256"] for v in videos}) == 24
    for row, src in zip(videos, PUBLIC_VIETNAMESE_VIDEOS):
        assert row["vid"] == src["vid"]
        assert row["rights"] == src["rights"]
    labels = load_labels_jsonl(ROOT / "labels/ext_vn24_eval.jsonl")
    new = load_labels_jsonl(ROOT / "labels/ext_vn24_unseen_eval.jsonl")
    assert labels == load_labels_jsonl(ROOT / "labels/ext_vn12_eval.jsonl") + new
    assert [q.qid for q in labels] == [f"PUB{i:02d}" for i in range(1, 73)]
    assert Counter(q.kind for q in new) == dict(ocr=9, speech=9, image=6, order=6, none=6)
    assert {a.vid for q in new for a in q.answers} == {v["vid"] for v in videos[12:]}
    store = IndexStore.open(ROOT / "index/ext-vn-24", verify_hashes=True)
    try:
        assert len(store.videos) == 24
        for row in videos:
            video = store.videos[row["vid"]]
            assert (video.duration_ms, video.sha256, video.rights) == (
                int(row["duration_ms"]), row["sha256"], row["rights"]
            )
        for label in labels:
            assert label.split == "ext"
            for answer in label.answers:
                assert answer.end_ms <= store.videos[answer.vid].duration_ms
                if label.kind == "order":
                    assert answer.events_ms[0][1] <= answer.events_ms[1][0]
        with closing(store.connect_ro()) as conn:
            assert not conn.execute("SELECT 1 FROM evidence JOIN videos USING(vid) WHERE end_ms > duration_ms").fetchone()
            assert [r[0] for r in conn.execute("SELECT id FROM evidence WHERE kind='ASR' ORDER BY id")] == store.text_evidence_ids.tolist()
    finally:
        store.close()


def test_failed_ffmpeg_preserves_last_good_thumbnails(tmp_path, monkeypatch):
    old = tmp_path / "EXT19_0000.jpg"
    old.write_bytes(b"previous")
    monkeypatch.setattr(ingest, "resolve_ffmpeg_binary", lambda name: name)

    def fail(cmd, **kwargs):
        Path(cmd[-1].replace("%05d", "00000")).write_bytes(b"partial")
        return subprocess.CompletedProcess(cmd, 1, stderr="interrupted")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(RuntimeError, match="interrupted"):
        ingest.extract_frames_1fps_with_pts(tmp_path / "x.mp4", "EXT19", tmp_path)
    assert list(tmp_path.iterdir()) == [old] and old.read_bytes() == b"previous"


def test_ext_vn24_default_index_benchmark_and_training_features(tmp_path, monkeypatch):
    monkeypatch.delenv("SIR_INDEX_DIR", raising=False)
    monkeypatch.setattr("sir.api._safe_bg_thumbs", lambda _: None)
    enc = DeterministicBagEncoder(dim=32)
    idx = build_index_atomic(
        tmp_path / "index/ext-vn-24", version="ext-vn-24", split="ext", encoder_id=enc.encoder_id,
        videos=[VideoRecord("EXT13", "EXT13.mp4", 13000, "G", "ext", "CC BY", "abc")],
        frames=[FrameRecord("EXT13", i * 1000, f"{i}.jpg") for i in range(13)],
        frame_vectors=enc.encode_texts(["nhật thực"] * 13),
        evidences=[RawEvidenceRecord("EXT13", "OCR", 12000, 14000, "nhật thực")],
    )
    old = tmp_path / "index/ext-vn-12"
    old.mkdir()
    (old / "manifest.json").touch()
    assert _resolve_default_index_and_data(tmp_path, None, None)[0] == idx
    app = create_app(project_root=ROOT, index_dir=idx, image_encoder=enc, text_encoder=enc)
    store = app.state.runtime.store
    try:
        with closing(store.connect_ro()) as conn:
            assert conn.execute("SELECT end_ms FROM evidence").fetchone()[0] == 13000
        client = TestClient(app)
        assert client.post("/api/quick-benchmark?unseen=true").json()["total_queries"] == 36
        assert client.post("/api/quick-benchmark").json()["total_queries"] == 72
        label = next(x for x in load_labels_jsonl(ROOT / "labels/ext_vn24_eval.jsonl") if x.qid == "PUB46")
        cfg = ExperimentConfig.from_yaml(ROOT / "configs/D1.yaml")
        sample = collect_candidate_pool_for_query(
            store, label, "nhật thực", cfg, image_encoder=enc, text_encoder=enc,
        )
        assert sample.features.shape == (len(sample.tious), 10)
        assert sample.features[:, 2].max() > 0
    finally:
        store.close()
