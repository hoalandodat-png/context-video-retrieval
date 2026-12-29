"""Lưu trữ chỉ mục theo phiên bản (`index/<version>/`) và kiểm tra toàn vẹn trước khi mở.

Thành phần trong mỗi thư mục chỉ mục:
- `index.db`           : SQLite chứa `meta`, `videos`, `shots` (PySceneDetect), `frames`, `windows`,
                         `evidence` và bảng ảo 2 cột `evidence_fts(tokens_nfc, tokens_ascii)`.
- `vectors.f32.npy`    : Ma trận nhúng khung hình `float32` chuẩn hóa L2 mở qua `mmap_mode="r"`.
- `text_vectors.f32.npy` (tùy chọn): Ma trận nhúng ngữ nghĩa câu thoại ASR `float32` chuẩn hóa L2
                         kèm `text_evidence_ids.i64.npy` phục vụ nhánh Hybrid Semantic ASR.
- `manifest.json`      : Chữ ký phiên bản, mô hình, chiều véc-tơ, cấu hình cửa sổ và mã băm SHA-256.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
from typing import Any

import numpy as np

from sir.vietnamese import TOKENIZER_ID, fold_vietnamese_ascii, tokenize_with_bigrams


L2_NORM_TOLERANCE = 1e-3


class IndexIntegrityError(RuntimeError):
    """Ném ra khi chỉ mục thiếu tệp, lệch chữ ký phiên bản, sai chuẩn L2 hoặc rò rỉ nhóm nguồn."""


@dataclass(frozen=True)
class VideoRecord:
    vid: str
    rel_path: str
    duration_ms: int
    source_group: str
    split: str
    rights: str
    sha256: str


@dataclass(frozen=True)
class ShotRecord:
    vid: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class FrameRecord:
    vid: str
    pts_ms: int
    thumb_rel: str


@dataclass(frozen=True)
class RawEvidenceRecord:
    vid: str
    kind: str  # 'ASR', 'OCR' hoặc 'CAPTION'
    start_ms: int
    end_ms: int
    raw_text: str
    conf: float = 1.0
    bbox: list[float] | None = None  # Lưu tọa độ tỉ lệ [0, 1] bền với cả video ngang/dọc
    lang: str = ""  # Mã ngôn ngữ tùy chọn ('vi', 'en', 'mixed', '')


@dataclass
class WindowSpec:
    win_id: int
    vid: str
    start_ms: int
    end_ms: int
    step_index: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_sliding_windows(duration_ms: int, window_ms: int = 8000, stride_ms: int = 4000) -> list[tuple[int, int]]:
    """Sinh lưới cửa sổ `[start_ms, end_ms)` giữ cả phần đuôi ngắn ở cuối tệp."""
    if duration_ms <= 0:
        raise ValueError(f"duration_ms phải > 0, nhận {duration_ms}")
    if duration_ms <= window_ms:
        return [(0, duration_ms)]
    spans: list[tuple[int, int]] = []
    pos = 0
    while pos < duration_ms:
        end = min(pos + window_ms, duration_ms)
        spans.append((pos, end))
        if end == duration_ms:
            break
        pos += stride_ms
    return spans


def indexable_asr_records(records: list[RawEvidenceRecord]) -> list[RawEvidenceRecord]:
    """Keep the embedding rows and SQLite evidence IDs in the same order."""
    return [e for e in records if e.kind == "ASR" and tokenize_with_bigrams(e.raw_text)[0]]


def indexable_semantic_records(records: list[RawEvidenceRecord]) -> list[RawEvidenceRecord]:
    """Trả danh sách đoạn ASR theo sau bởi CAPTION giữ đúng thứ tự để nhúng song song vào `text_vectors`."""
    asrs = [e for e in records if e.kind == "ASR" and tokenize_with_bigrams(e.raw_text)[0]]
    caps = [e for e in records if e.kind == "CAPTION" and tokenize_with_bigrams(e.raw_text)[0]]
    return asrs + caps


def preprocess_ocr_records(
    records: list[RawEvidenceRecord],
    min_conf: float = 0.5,
    min_chars: int = 2,
    merge_gap_ms: int = 2500,
    watermark_ratio_limit: float = 0.60,
) -> list[RawEvidenceRecord]:
    """Lọc nhiễu OCR, gộp chữ trùng trên khung kề nhau (bền với dao động dấu nhẹ giữa các khung)
    và loại logo/băng chữ cố định xuất hiện trên `> 60%` số mốc thời gian có chữ của cùng một video.
    """
    by_vid: dict[str, list[RawEvidenceRecord]] = {}
    for rec in records:
        if rec.kind != "OCR":
            continue
        txt = rec.raw_text.strip()
        if rec.conf < min_conf or len(txt) < min_chars:
            continue
        if rec.bbox is not None:
            if len(rec.bbox) != 4 or any(c < -0.01 or c > 1.01 for c in rec.bbox):
                raise ValueError(f"OCR bbox bắt buộc lưu theo tỉ lệ [0, 1], nhận {rec.bbox}")
        by_vid.setdefault(rec.vid, []).append(rec)

    def _diacritic_richness(s: str) -> tuple[int, float]:
        non_ascii = sum(1 for ch in s if ord(ch) > 127)
        return non_ascii, float(len(s))

    cleaned: list[RawEvidenceRecord] = []
    for vid, items in by_vid.items():
        items.sort(key=lambda r: (r.start_ms, r.end_ms))
        # Đếm theo số mốc khung hình phân biệt (distinct start_ms) trên chuỗi đã bỏ dấu
        # để lọc đúng banner/logo cố định kể cả khi mỗi khung có nhiều dòng chữ.
        def _wm_key(raw: str) -> str:
            folded = " ".join(fold_vietnamese_ascii(raw).split())
            alnum = re.sub(r"[^a-z0-9]+", "", folded)
            return alnum if len(alnum) >= 4 else folded

        distinct_frames = {r.start_ms for r in items}
        n_frames_with_ocr = len(distinct_frames)
        frame_presence: dict[str, set[int]] = {}
        for r in items:
            key_ascii = _wm_key(r.raw_text)
            if key_ascii:
                frame_presence.setdefault(key_ascii, set()).add(r.start_ms)

        watermarks: set[str] = set()
        if n_frames_with_ocr >= 5:
            for key_ascii, seen_ts in frame_presence.items():
                if (len(seen_ts) / n_frames_with_ocr) > watermark_ratio_limit:
                    watermarks.add(key_ascii)

        # Gộp các khung OCR liên tiếp có cùng nội dung ASCII (ưu tiên giữ bản giàu dấu tiếng Việt & conf cao hơn)
        merged: list[RawEvidenceRecord] = []
        for r in items:
            key_ascii = _wm_key(r.raw_text)
            if not key_ascii or key_ascii in watermarks:
                continue
            prev_ascii = _wm_key(merged[-1].raw_text) if merged else ""
            if (
                merged
                and prev_ascii == key_ascii
                and r.start_ms - merged[-1].end_ms <= merge_gap_ms
            ):
                prev = merged[-1]
                pick_new = (_diacritic_richness(r.raw_text), r.conf) > (
                    _diacritic_richness(prev.raw_text),
                    prev.conf,
                )
                merged[-1] = RawEvidenceRecord(
                    vid=vid,
                    kind="OCR",
                    start_ms=prev.start_ms,
                    end_ms=max(prev.end_ms, r.end_ms),
                    raw_text=r.raw_text if pick_new else prev.raw_text,
                    conf=max(prev.conf, r.conf),
                    bbox=prev.bbox or r.bbox,
                )
            else:
                merged.append(r)
        cleaned.extend(merged)
    return cleaned


def validate_l2_normalized(vectors: np.ndarray, label: str = "vectors") -> None:
    """Kiểm tra `dtype == float32` và mọi hàng véc-tơ đều có chuẩn L2 nằm trong `1 ± 1e-3`."""
    if vectors.ndim != 2:
        raise IndexIntegrityError(f"{label} phải là ma trận 2 chiều, nhận shape={vectors.shape}")
    if vectors.dtype != np.float32:
        raise IndexIntegrityError(f"{label} phải có dtype=float32, nhận {vectors.dtype}")
    if vectors.shape[0] == 0:
        return
    norms = np.linalg.norm(vectors, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    if not np.isfinite(max_err) or max_err > L2_NORM_TOLERANCE:
        raise IndexIntegrityError(
            f"Cổng kiểm L2 thất bại trên {label}: sai số cực đại |‖v‖ - 1| = {max_err:.6f} > {L2_NORM_TOLERANCE}"
        )


def build_index_atomic(
    out_dir: Path,
    *,
    version: str,
    split: str,
    encoder_id: str,
    videos: list[VideoRecord],
    frames: list[FrameRecord],
    frame_vectors: np.ndarray,
    evidences: list[RawEvidenceRecord],
    shots: list[ShotRecord] | None = None,
    text_encoder_id: str | None = None,
    asr_text_vectors: np.ndarray | None = None,
    window_ms: int = 8000,
    stride_ms: int = 4000,
) -> Path:
    """Ghi chỉ mục nguyên tử vào `out_dir.tmp` rồi hoán đổi sang `out_dir` (không bao giờ để lại chỉ mục hỏng)."""
    if len(frames) != frame_vectors.shape[0]:
        raise IndexIntegrityError(
            f"Số dòng frames ({len(frames)}) khác số hàng vectors ({frame_vectors.shape[0]})"
        )
    validate_l2_normalized(frame_vectors, "vectors.f32.npy")

    # Chống rò rỉ nhóm nguồn giữa các tập (nếu nạp danh mục hỗn hợp) và kiểm tra quyền dùng
    group_splits: dict[str, set[str]] = {}
    for v in videos:
        if not v.rights.strip():
            raise IndexIntegrityError(f"Video {v.vid} thiếu thông tin quyền dùng (rights)")
        if Path(v.rel_path).is_absolute():
            raise IndexIntegrityError(f"Video {v.vid} phải lưu đường dẫn tương đối, nhận {v.rel_path}")
        group_splits.setdefault(v.source_group, set()).add(v.split)
    leaked = [g for g, sps in group_splits.items() if len(sps) > 1]
    if leaked:
        raise IndexIntegrityError(f"Phát hiện trùng nhóm nguồn giữa Dev và Test: {leaked}")

    asr_records = indexable_asr_records(evidences)
    ocr_records = preprocess_ocr_records([e for e in evidences if e.kind == "OCR"])
    caption_records = [e for e in evidences if e.kind == "CAPTION" and tokenize_with_bigrams(e.raw_text)[0]]
    all_evidences = asr_records + ocr_records + caption_records

    embed_captions = False
    if asr_text_vectors is not None:
        if asr_text_vectors.shape[0] == len(asr_records):
            embed_captions = False
        elif caption_records and asr_text_vectors.shape[0] == len(asr_records) + len(caption_records):
            embed_captions = True
        else:
            raise IndexIntegrityError(
                f"Số hàng asr_text_vectors ({asr_text_vectors.shape[0]}) != số đoạn ASR ({len(asr_records)}) "
                f"hoặc ASR+CAPTION ({len(asr_records) + len(caption_records)})"
            )
        validate_l2_normalized(asr_text_vectors, "text_vectors.f32.npy")

    out_dir = out_dir.resolve()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp"
    backup_dir = out_dir.parent / f".{out_dir.name}.bak"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        vec_path = tmp_dir / "vectors.f32.npy"
        np.save(vec_path, frame_vectors)

        db_path = tmp_dir / "index.db"
        conn = sqlite3.connect(db_path)
        try:
            conn.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA foreign_keys = ON;

                CREATE TABLE meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE videos (
                    vid TEXT PRIMARY KEY,
                    rel_path TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL CHECK(duration_ms > 0),
                    source_group TEXT NOT NULL,
                    split TEXT NOT NULL,
                    rights TEXT NOT NULL,
                    sha256 TEXT NOT NULL
                );

                CREATE TABLE shots (
                    shot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vid TEXT NOT NULL REFERENCES videos(vid),
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL CHECK(end_ms > start_ms)
                );

                CREATE TABLE frames (
                    frame_id INTEGER PRIMARY KEY,
                    vid TEXT NOT NULL REFERENCES videos(vid),
                    pts_ms INTEGER NOT NULL CHECK(pts_ms >= 0),
                    thumb_rel TEXT NOT NULL,
                    vector_row INTEGER NOT NULL UNIQUE
                );

                CREATE TABLE windows (
                    win_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vid TEXT NOT NULL REFERENCES videos(vid),
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL CHECK(end_ms > start_ms),
                    step_index INTEGER NOT NULL,
                    coverage_count INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE evidence (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vid TEXT NOT NULL REFERENCES videos(vid),
                    kind TEXT NOT NULL CHECK(kind IN ('ASR', 'OCR', 'CAPTION')),
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL CHECK(end_ms > start_ms),
                    raw_text TEXT NOT NULL,
                    tokens_nfc TEXT NOT NULL,
                    tokens_ascii TEXT NOT NULL,
                    bbox_json TEXT,
                    conf REAL NOT NULL,
                    window_coverage INTEGER NOT NULL DEFAULT 1,
                    lang TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE scene_captions (
                    scene_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vid TEXT NOT NULL REFERENCES videos(vid),
                    start_ms INTEGER NOT NULL,
                    end_ms INTEGER NOT NULL CHECK(end_ms > start_ms),
                    caption_vi TEXT NOT NULL,
                    caption_en TEXT NOT NULL DEFAULT '',
                    actions_json TEXT NOT NULL DEFAULT '[]',
                    entities_json TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'extractive',
                    model_id TEXT NOT NULL DEFAULT ''
                );

                CREATE VIRTUAL TABLE evidence_fts USING fts5(
                    tokens_nfc,
                    tokens_ascii,
                    content='evidence',
                    content_rowid='id',
                    tokenize="unicode61 remove_diacritics 0 tokenchars '_'"
                );
                """
            )

            dim = int(frame_vectors.shape[1])
            meta_kv = {
                "version": version,
                "split": split,
                "encoder_id": encoder_id,
                "dim": str(dim),
                "text_encoder_id": text_encoder_id or "",
                "tokenizer_id": TOKENIZER_ID,
                "window_ms": str(window_ms),
                "stride_ms": str(stride_ms),
            }
            conn.executemany("INSERT INTO meta(key, value) VALUES (?, ?)", list(meta_kv.items()))

            for v in videos:
                conn.execute(
                    "INSERT INTO videos(vid, rel_path, duration_ms, source_group, split, rights, sha256) VALUES (?,?,?,?,?,?,?)",
                    (v.vid, v.rel_path, v.duration_ms, v.source_group, v.split, v.rights, v.sha256),
                )

            # Bảng shots (PySceneDetect): nếu chưa truyền thì mặc định 1 cú máy trọn video
            vid_map = {v.vid: v for v in videos}
            effective_shots = shots if shots is not None else [
                ShotRecord(vid=v.vid, start_ms=0, end_ms=v.duration_ms) for v in videos
            ]
            for sh in effective_shots:
                conn.execute(
                    "INSERT INTO shots(vid, start_ms, end_ms) VALUES (?, ?, ?)",
                    (sh.vid, sh.start_ms, min(sh.end_ms, vid_map[sh.vid].duration_ms)),
                )

            for row_idx, fr in enumerate(frames):
                conn.execute(
                    "INSERT INTO frames(frame_id, vid, pts_ms, thumb_rel, vector_row) VALUES (?, ?, ?, ?, ?)",
                    (row_idx, fr.vid, fr.pts_ms, fr.thumb_rel, row_idx),
                )

            # Sinh lưới cửa sổ cho từng video
            win_by_vid: dict[str, list[tuple[int, int]]] = {}
            total_windows = 0
            for v in videos:
                w_spans = generate_sliding_windows(v.duration_ms, window_ms=window_ms, stride_ms=stride_ms)
                win_by_vid[v.vid] = w_spans
                for step_i, (ws, we) in enumerate(w_spans):
                    conn.execute(
                        "INSERT INTO windows(vid, start_ms, end_ms, step_index) VALUES (?, ?, ?, ?)",
                        (v.vid, ws, we, step_i),
                    )
                    total_windows += 1

            # Ghi bằng chứng ASR + OCR + CAPTION (lưu số cửa sổ giao nhau và ngôn ngữ từng đoạn)
            asr_evidence_ids: list[int] = []
            caption_evidence_ids: list[int] = []
            ocr_count = 0
            caption_count = 0
            for ev in all_evidences:
                tok_nfc, tok_ascii = tokenize_with_bigrams(ev.raw_text)
                if not tok_nfc:
                    continue
                # An OCR sample at the last frame may extend past the end of the clip.
                end_ms = min(ev.end_ms, vid_map[ev.vid].duration_ms)
                if not 0 <= ev.start_ms < end_ms:
                    raise IndexIntegrityError(f"Khoảng {ev.kind} không hợp lệ cho {ev.vid}: {ev.start_ms}–{end_ms}")
                w_spans = win_by_vid[ev.vid]
                cov = sum(1 for (ws, we) in w_spans if min(we, end_ms) > max(ws, ev.start_ms))
                cov = max(1, cov)
                bbox_str = json.dumps(ev.bbox) if ev.bbox is not None else None
                cur = conn.execute(
                    """
                    INSERT INTO evidence(vid, kind, start_ms, end_ms, raw_text, tokens_nfc, tokens_ascii, bbox_json, conf, window_coverage, lang)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ev.vid,
                        ev.kind,
                        ev.start_ms,
                        end_ms,
                        ev.raw_text,
                        tok_nfc,
                        tok_ascii,
                        bbox_str,
                        ev.conf,
                        cov,
                        ev.lang or "",
                    ),
                )
                ev_id = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO evidence_fts(rowid, tokens_nfc, tokens_ascii) VALUES (?, ?, ?)",
                    (ev_id, tok_nfc, tok_ascii),
                )
                if ev.kind == "ASR":
                    asr_evidence_ids.append(ev_id)
                elif ev.kind == "OCR":
                    ocr_count += 1
                else:
                    caption_evidence_ids.append(ev_id)
                    caption_count += 1

            conn.commit()
        finally:
            conn.close()

        file_hashes: dict[str, str] = {
            "index.db": sha256_file(db_path),
            "vectors.f32.npy": sha256_file(vec_path),
        }

        if asr_text_vectors is not None:
            sem_ids = asr_evidence_ids + caption_evidence_ids if embed_captions else asr_evidence_ids
            if len(sem_ids) != asr_text_vectors.shape[0]:
                raise IndexIntegrityError("Lệch số đoạn ngữ nghĩa sau bước tách token")
            tvec_path = tmp_dir / "text_vectors.f32.npy"
            tids_path = tmp_dir / "text_evidence_ids.i64.npy"
            np.save(tvec_path, asr_text_vectors)
            np.save(tids_path, np.asarray(sem_ids, dtype=np.int64))
            file_hashes["text_vectors.f32.npy"] = sha256_file(tvec_path)
            file_hashes["text_evidence_ids.i64.npy"] = sha256_file(tids_path)

        counts_dict: dict[str, int] = {
            "videos": len(videos),
            "frames": len(frames),
            "windows": total_windows,
            "asr": len(asr_evidence_ids),
            "ocr": ocr_count,
            "shots": len(shots) if shots is not None else len(videos),
        }
        if caption_count > 0:
            counts_dict["caption"] = caption_count

        manifest = {
            "version": version,
            "split": split,
            "encoder_id": encoder_id,
            "dim": int(frame_vectors.shape[1]),
            "text_encoder_id": text_encoder_id or "",
            "text_dim": int(asr_text_vectors.shape[1]) if asr_text_vectors is not None else 0,
            "tokenizer_id": TOKENIZER_ID,
            "window_cfg": {"window_ms": window_ms, "stride_ms": stride_ms},
            "counts": counts_dict,
            "file_hashes": file_hashes,
        }
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Hoán đổi thư mục nguyên tử có bản sao lưu tự phục hồi nếu lỗi hệ điều hành
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if out_dir.exists():
            os.replace(out_dir, backup_dir)
        try:
            os.replace(tmp_dir, out_dir)
        except Exception:
            if backup_dir.exists() and not out_dir.exists():
                os.replace(backup_dir, out_dir)
            raise
        finally:
            if backup_dir.exists():
                shutil.rmtree(backup_dir)

        return out_dir
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


@dataclass
class IndexStore:
    """Đối tượng chỉ đọc gắn với 1 phiên bản chỉ mục đã vượt qua toàn bộ cổng kiểm tra."""

    index_dir: Path
    manifest: dict[str, Any]
    vectors: np.ndarray
    text_vectors: np.ndarray | None
    text_evidence_ids: np.ndarray | None
    videos: dict[str, VideoRecord]
    windows: list[WindowSpec]
    windows_by_vid: dict[str, list[WindowSpec]]
    frames_by_vid: dict[str, list[tuple[int, int, str]]]  # [(frame_id/vector_row, pts_ms, thumb_rel)]
    frame_lookup: dict[int, tuple[str, int, str]]  # frame_id -> (vid, pts_ms, thumb_rel)
    shots_by_vid: dict[str, list[tuple[int, int]]]
    _db_path: Path = field(repr=False)

    @property
    def version(self) -> str:
        return str(self.manifest["version"])

    @property
    def dim(self) -> int:
        return int(self.manifest["dim"])

    def close(self) -> None:
        """Giải phóng handle `mmap` trên Windows NTFS để có thể xóa hoặc hoán đổi thư mục chỉ mục an toàn."""
        for arr_attr in ("vectors", "text_vectors", "text_evidence_ids"):
            arr = getattr(self, arr_attr, None)
            mmap_obj = getattr(arr, "_mmap", None) if arr is not None else None
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except Exception:
                    pass

    def connect_ro(self) -> sqlite3.Connection:
        uri = f"file:{self._db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    @classmethod
    def open(
        cls,
        index_dir: str | Path,
        *,
        expected_encoder_id: str | None = None,
        verify_hashes: bool = False,
        l2_sample_size: int = 256,
    ) -> "IndexStore":
        idx_path = Path(index_dir).resolve()
        manifest_path = idx_path / "manifest.json"
        db_path = idx_path / "index.db"
        vec_path = idx_path / "vectors.f32.npy"

        for req in (manifest_path, db_path, vec_path):
            if not req.is_file():
                raise IndexIntegrityError(f"Thiếu tệp chỉ mục bắt buộc: {req}")

        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IndexIntegrityError(f"manifest.json lỗi định dạng: {exc}") from exc

        if expected_encoder_id and manifest.get("encoder_id") != expected_encoder_id:
            raise IndexIntegrityError(
                f"Lệch mô hình mã hóa: chỉ mục dùng '{manifest.get('encoder_id')}', yêu cầu '{expected_encoder_id}'"
            )

        if verify_hashes:
            for rel_name, expected_sha in manifest.get("file_hashes", {}).items():
                target = idx_path / rel_name
                if not target.is_file() or sha256_file(target) != expected_sha:
                    raise IndexIntegrityError(f"Sai mã băm SHA-256 trên tệp chỉ mục {rel_name}")

        vectors = np.load(vec_path, mmap_mode="r")
        if vectors.ndim != 2 or vectors.dtype != np.float32:
            raise IndexIntegrityError(f"vectors.f32.npy sai kiểu/chiều: {vectors.shape}, {vectors.dtype}")
        if vectors.shape[1] != int(manifest["dim"]):
            raise IndexIntegrityError(
                f"Chiều véc-tơ ({vectors.shape[1]}) khác manifest.dim ({manifest['dim']})"
            )

        # Kiểm mẫu chuẩn L2 ngay khi mở chỉ mục
        if vectors.shape[0] > 0:
            step = max(1, vectors.shape[0] // l2_sample_size)
            sample = np.asarray(vectors[::step], dtype=np.float32)
            validate_l2_normalized(sample, "mẫu vectors.f32.npy")

        text_vectors: np.ndarray | None = None
        text_evidence_ids: np.ndarray | None = None
        tvec_path = idx_path / "text_vectors.f32.npy"
        tids_path = idx_path / "text_evidence_ids.i64.npy"
        if tvec_path.is_file() and tids_path.is_file():
            text_vectors = np.load(tvec_path, mmap_mode="r")
            text_evidence_ids = np.load(tids_path, mmap_mode="r")
            if text_vectors.shape[0] != text_evidence_ids.shape[0]:
                raise IndexIntegrityError("Lệch số dòng giữa text_vectors và text_evidence_ids")
            if text_vectors.shape[0] > 0:
                validate_l2_normalized(np.asarray(text_vectors[:l2_sample_size]), "text_vectors.f32.npy")

        uri = f"file:{db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
            for check_key in ("version", "split", "encoder_id", "tokenizer_id"):
                if str(meta.get(check_key)) != str(manifest.get(check_key)):
                    raise IndexIntegrityError(
                        f"Lệch khóa '{check_key}' giữa SQLite meta ({meta.get(check_key)}) và manifest ({manifest.get(check_key)})"
                    )
            if int(meta.get("dim", -1)) != int(manifest["dim"]):
                raise IndexIntegrityError("Lệch chiều dim giữa SQLite meta và manifest.json")

            frame_rows = conn.execute(
                "SELECT frame_id, vid, pts_ms, thumb_rel, vector_row FROM frames ORDER BY vector_row ASC"
            ).fetchall()
            if len(frame_rows) != vectors.shape[0]:
                raise IndexIntegrityError(
                    f"COUNT(frames)={len(frame_rows)} khác số hàng vectors.f32.npy={vectors.shape[0]}"
                )
            for idx_i, fr in enumerate(frame_rows):
                if int(fr["vector_row"]) != idx_i or int(fr["frame_id"]) != idx_i:
                    raise IndexIntegrityError(
                        f"Lệch vector_row / frame_id tại vị trí {idx_i}"
                    )

            videos: dict[str, VideoRecord] = {}
            for vr in conn.execute("SELECT * FROM videos ORDER BY vid ASC"):
                videos[vr["vid"]] = VideoRecord(
                    vid=vr["vid"],
                    rel_path=vr["rel_path"],
                    duration_ms=int(vr["duration_ms"]),
                    source_group=vr["source_group"],
                    split=vr["split"],
                    rights=vr["rights"],
                    sha256=vr["sha256"],
                )

            windows: list[WindowSpec] = []
            windows_by_vid: dict[str, list[WindowSpec]] = {v: [] for v in videos}
            for wr in conn.execute(
                "SELECT win_id, vid, start_ms, end_ms, step_index FROM windows ORDER BY vid ASC, step_index ASC"
            ):
                w = WindowSpec(
                    win_id=int(wr["win_id"]),
                    vid=wr["vid"],
                    start_ms=int(wr["start_ms"]),
                    end_ms=int(wr["end_ms"]),
                    step_index=int(wr["step_index"]),
                )
                windows.append(w)
                windows_by_vid[w.vid].append(w)

            frames_by_vid: dict[str, list[tuple[int, int, str]]] = {v: [] for v in videos}
            frame_lookup: dict[int, tuple[str, int, str]] = {}
            for fr in frame_rows:
                fid = int(fr["frame_id"])
                vid = fr["vid"]
                pts = int(fr["pts_ms"])
                th = fr["thumb_rel"]
                frames_by_vid[vid].append((fid, pts, th))
                frame_lookup[fid] = (vid, pts, th)

            shots_by_vid: dict[str, list[tuple[int, int]]] = {v: [] for v in videos}
            for sr in conn.execute("SELECT vid, start_ms, end_ms FROM shots ORDER BY vid ASC, start_ms ASC"):
                shots_by_vid[sr["vid"]].append((int(sr["start_ms"]), int(sr["end_ms"])))
        finally:
            conn.close()

        return cls(
            index_dir=idx_path,
            manifest=manifest,
            vectors=vectors,
            text_vectors=text_vectors,
            text_evidence_ids=text_evidence_ids,
            videos=videos,
            windows=windows,
            windows_by_vid=windows_by_vid,
            frames_by_vid=frames_by_vid,
            frame_lookup=frame_lookup,
            shots_by_vid=shots_by_vid,
            _db_path=db_path,
        )
