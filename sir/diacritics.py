"""Khôi phục dấu tiếng Việt cho bộ mã hóa. Tìm kiếm chỉ đọc trọng số cục bộ."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from functools import lru_cache
import hashlib
import json
import logging
from pathlib import Path
import re
from threading import Lock
from typing import TYPE_CHECKING

from sir.bilingual import detect_query_language, is_english_token
from sir.vietnamese import LEADING_QUERY_STOPWORDS, fold_vietnamese_ascii, is_unaccented

if TYPE_CHECKING:
    from sir.storage import IndexStore

MODEL_ID = "ai4irl/clavi-accent-restoration"
REVISION = "940c6d81842f88c0ca70b166a3031e0dd54e5dec"
_CHECKSUMS = {
    "config.json": "a9a981238294e1539b2b1b7dbe77f99dd271f9554580ac2bd530329b3597c60c",
    "vocab.json": "6cb82c63ef2f7e8c79c5d684d4390c49283d29ba0cb4dc4e3121cbf8eb5606a4",
    "model.safetensors": "7b12c43f0184054d61397e1dff1e0ede3e0afad80f85218d6b083fe55d2d8c14",
}
_LOG = logging.getLogger(__name__)
_LOAD_LOCK = Lock()
_TOKEN = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")
_PREFIX = {fold_vietnamese_ascii(w): w for w in LEADING_QUERY_STOPWORDS if not w.isascii()}


def _files(*, download: bool) -> dict[str, Path]:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    paths = {}
    for name, expected in _CHECKSUMS.items():
        filename = f"vi-VN/{name}"
        if download:
            path = hf_hub_download(MODEL_ID, filename, revision=REVISION, token=False)
        else:
            path = try_to_load_from_cache(MODEL_ID, filename, revision=REVISION)
        if not isinstance(path, str):
            raise FileNotFoundError(f"Thiếu {filename}. Chạy python -m sir.diacritics --download")
        with open(path, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 không khớp cho {filename}")
        paths[name] = Path(path)
    return paths


class _Restorer:
    """BiLSTM ký tự của Claví vi-VN v3, chỉ chọn biến thể cùng chữ cái gốc."""

    def __init__(self, paths: dict[str, Path], device: str):
        import torch.nn as nn
        from safetensors.torch import load_file

        cfg = json.loads(paths["config.json"].read_text(encoding="utf-8"))
        vocab = json.loads(paths["vocab.json"].read_text(encoding="utf-8"))
        self.lookup = {char: i for i, char in enumerate(vocab["vocab"])}
        self.unk = self.lookup[vocab["unk_token"]]
        self.families = vocab["accent_families"]
        size, dim, hidden = cfg["vocab_size"], cfg["embedding_dim"], cfg["hidden_dim"]
        model = nn.Module()
        model.embedding = nn.Embedding(size, dim)
        model.encoder = nn.LSTM(dim, hidden, cfg["num_layers"], batch_first=True, bidirectional=True)
        model.head = nn.Linear(2 * hidden, size)
        model.load_state_dict(load_file(paths["model.safetensors"]))
        self.model = model.eval().to(device)
        self.device = device

    def predict(self, text: str) -> str:
        import torch

        with torch.inference_mode():
            ids = torch.tensor([[self.lookup.get(c, self.unk) for c in text]], device=self.device)
            states, _ = self.model.encoder(self.model.embedding(ids))
            logits = self.model.head(states)[0].cpu().numpy()
        return "".join(
            max(self.families[c], key=lambda variant: logits[i, self.lookup[variant]])
            if c in self.families else c for i, c in enumerate(text)
        )


@lru_cache(maxsize=2)
def _load(device: str) -> _Restorer | None:
    try:
        return _Restorer(_files(download=False), device)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        _LOG.warning("Bỏ qua khôi phục dấu tiếng Việt. %s", exc)
        return None


def _editable_words(text: str) -> list[re.Match[str]]:
    """Giữ nguyên mã, số điện thoại, chữ viết tắt và từ tiếng Anh (tránh thêm dấu hỏng từ khóa EN)."""
    if not is_unaccented(text):
        return []
    lang = detect_query_language(text)
    if lang == "en":
        return []
    all_caps = text.isupper()
    return [
        m for m in _TOKEN.finditer(text)
        if m[0].isalpha()
        and (all_caps or len(m[0]) == 1 or not m[0].isupper())
        and not (lang == "mixed" and is_english_token(m[0]))
    ]


def _context_forms(
    store: IndexStore, tokens: list[str], kinds: tuple[str, ...], restrict_vids: set[str] | None,
) -> dict[int, str]:
    """Sửa âm tiết khi các cặp từ lân cận trong chỉ mục nhất trí về dấu."""
    positions = defaultdict(list)
    for i, (a, b) in enumerate(zip(tokens, tokens[1:])):
        if a.isalpha() and b.isalpha():
            positions[f"{a}_{b}"].append(i)
    if not positions or not kinds:
        return {}
    expr = "tokens_ascii : (" + " OR ".join(f'"{pair}"' for pair in positions) + ")"
    votes = defaultdict(Counter)
    with closing(store.connect_ro()) as conn:
        rows = conn.execute(
            """
            SELECT e.vid, e.tokens_nfc, e.tokens_ascii
            FROM evidence_fts JOIN evidence e ON e.id = evidence_fts.rowid
            WHERE evidence_fts MATCH ? AND e.kind IN (?, ?)
            ORDER BY rank, e.id LIMIT 100
            """, (expr, kinds[0], kinds[-1]),
        )
        for row in rows:
            if restrict_vids and row["vid"] not in restrict_vids:
                continue
            # Hai cặp cùng chứa một từ trong một dòng chỉ là một quan sát.
            seen = set()
            for plain, original in zip(row["tokens_ascii"].split(), row["tokens_nfc"].split()):
                if plain not in positions:
                    continue
                a, b = original.split("_", 1)
                for i in positions[plain]:
                    seen.add((i, a))
                    seen.add((i + 1, b))
            for i, word in seen:
                votes[i][word] += 1
    forms = {}
    for i, counts in votes.items():
        word, count = counts.most_common(1)[0]
        if len(counts) == 1 and count >= 2 and not word.isascii() and fold_vietnamese_ascii(word) == tokens[i]:
            forms[i] = word
    return forms


def restore_clauses(
    clauses: list[str], device: str | None, *, store: IndexStore | None = None,
    kinds: tuple[str, ...] = (), restrict_vids: set[str] | None = None,
) -> tuple[list[str], str]:
    """Xử lý sau khi tách vế. Không lưu truy vấn hay tải mô hình qua mạng."""
    eligible = [(i, _editable_words(text)) for i, text in enumerate(clauses)]
    eligible = [(i, words) for i, words in eligible if len(words) >= 2]
    if not eligible:
        return clauses, "skipped"
    if device is None:
        return clauses, "unavailable"
    with _LOAD_LOCK:
        model = _load(device)
    if model is None:
        return clauses, "unavailable"
    result = clauses.copy()
    for i, words in eligible:
        raw = clauses[i]
        try:
            predicted = model.predict(raw.lower())
        except RuntimeError as exc:
            _LOG.warning("Không thể thêm dấu. %s", exc)
            return clauses, "unavailable"
        if len(predicted) != len(raw) or fold_vietnamese_ascii(predicted) != raw.lower():
            continue
        spans = list(_TOKEN.finditer(raw))
        tokens = [m[0].lower() for m in spans]
        forms = _context_forms(store, tokens, kinds, restrict_vids) if store is not None else {}
        # Các từ mở đầu theo ngữ pháp tìm kiếm thường bị đoán thành danh từ.
        if tokens[0] in {"tim", "doan", "canh", "khuc", "video", "clip"} and tokens[1] in _PREFIX:
            for j, token in enumerate(tokens):
                if token not in _PREFIX:
                    break
                forms.setdefault(j, _PREFIX[token])
        chars = list(raw)
        editable = {word.start() for word in words}
        for j, word in enumerate(spans):
            if word.start() not in editable:
                continue
            replacement = forms.get(j, predicted[word.start():word.end()])
            for k, char in enumerate(replacement, start=word.start()):
                chars[k] = char.upper() if raw[k].isupper() else char
        result[i] = "".join(chars)
    return result, "restored" if result != clauses else "unchanged"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cài đặt và xác minh Claví vi-VN để dùng ngoại tuyến")
    parser.add_argument("--download", action="store_true", help="Tải trọng số vào bộ nhớ đệm Hugging Face")
    args = parser.parse_args()
    print(_files(download=args.download)["model.safetensors"])
