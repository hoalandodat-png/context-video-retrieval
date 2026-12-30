"""Kiểm thử toàn vẹn, tách rời nguồn và cân bằng nhãn của tập kiểm định độc lập `heldout-30`."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import urllib.parse

from sir.evaluate import load_labels_jsonl
from sir.storage import IndexStore

ROOT = Path(__file__).resolve().parent.parent


def _extract_commons_files(md_path: Path) -> set[str]:
    text = md_path.read_text(encoding="utf-8")
    return {
        urllib.parse.unquote(m.group(1)).replace("_", " ").strip().lower()
        for m in re.finditer(r"commons\.wikimedia\.org/wiki/(File:[^)\s]+)", text)
    }


def test_heldout30_disjoint_from_existing_corpora() -> None:
    ho_files = _extract_commons_files(ROOT / "docs" / "Nguon-video-Heldout-30.md")
    assert len(ho_files) == 30

    existing = _extract_commons_files(ROOT / "docs" / "Nguon-video-Ext-VN-24.md") | _extract_commons_files(
        ROOT / "docs" / "Nguon-video-Bilingual-VI-EN.md"
    )
    assert len(ho_files & existing) == 0

    with (ROOT / "data" / "heldout_30.csv").open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    assert [r["vid"] for r in rows] == [f"HO{i:02d}" for i in range(1, 31)]


def test_heldout30_index_and_labels_integrity() -> None:
    idx_dir = ROOT / "index" / "heldout-30"
    store = IndexStore.open(idx_dir, verify_hashes=True)
    try:
        assert store.version == "heldout-30"
        assert store.manifest["split"] == "ext"
        assert len(store.videos) == 30
        assert store.manifest["counts"]["asr"] > 250
        assert store.manifest["counts"]["ocr"] > 3000

        labels = load_labels_jsonl(ROOT / "labels" / "heldout_30_eval.jsonl")
        assert len(labels) == 60
        kinds = Counter(lbl.kind for lbl in labels)
        assert kinds == {"image": 12, "speech": 12, "ocr": 12, "order": 12, "none": 12}

        pairs = Counter(lbl.pair_id for lbl in labels if lbl.pair_id)
        assert len(pairs) == 6
        assert all(cnt == 2 for cnt in pairs.values())

        for lbl in labels:
            assert lbl.split == "ext"
            for ans in lbl.answers:
                vrec = store.videos.get(ans.vid)
                assert vrec is not None, f"{lbl.qid} trỏ tới video không có trong heldout-30: {ans.vid}"
                assert 0 <= ans.start_ms < ans.end_ms <= vrec.duration_ms
    finally:
        store.close()

    # Kiểm tra tóm tắt kết quả chính thức đã lưu và khớp mã băm manifest chuẩn LF (bền với CRLF/LF giữa Windows và Linux)
    mf_sha = hashlib.sha256((idx_dir / "manifest.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for stem in ("base224_60q_accented", "base224_60q_unaccented"):
        p = ROOT / "benchmarks" / "heldout_30" / f"{stem}.json"
        assert p.is_file()
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["index"] == "heldout-30"
        assert data["manifest_sha256"] == mf_sha
        assert "D1" in data["configs"]
