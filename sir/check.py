"""Cổng tự kiểm chỉ mục và chạy câu Canary từng nhánh trước khi gộp RRF (`python -m sir.check`).

Chặn đứng lỗi "nhánh chết ngầm" (ví dụ bảng FTS5 rỗng, vector sai chuẩn L2 hoặc lệch phiên bản)
ngay trước khi gắn chỉ mục vào `sir.api` hay chạy `sir.evaluate`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

from sir.contracts import ExperimentConfig
from sir.encoders import DeterministicBagEncoder, QueryEncoderProtocol, Siglip2Encoder
from sir.search import search_index
from sir.storage import IndexIntegrityError, IndexStore, validate_l2_normalized


@dataclass(frozen=True)
class CanaryCheckSpec:
    channel: str  # 'image', 'asr', 'ocr'
    query: str
    expected_vid: str
    min_start_ms: int = 0
    max_end_ms: int = 10_000_000


def run_canary_checks(
    store: IndexStore,
    canaries: list[CanaryCheckSpec],
    image_encoder: QueryEncoderProtocol | None = None,
) -> list[str]:
    """Chạy kiểm tra độc lập từng nhánh trước fusion; ném `IndexIntegrityError` nếu nhánh chết ngầm."""
    validate_l2_normalized(store.vectors[: min(1024, store.vectors.shape[0])], "vectors.f32.npy")
    messages: list[str] = []

    for spec in canaries:
        ch = spec.channel.lower()
        cfg = ExperimentConfig(
            config_id=f"CANARY_{ch.upper()}",
            enable_image=(ch == "image"),
            enable_asr=(ch == "asr"),
            enable_ocr=(ch == "ocr"),
            enable_temporal_dp=False,
            enable_rejection=False,
        )
        resp = search_index(store, spec.query, cfg, image_encoder=image_encoder, k=3)
        if resp.status != "ok" or not resp.hits:
            raise IndexIntegrityError(
                f"Canary nhánh '{ch}' THẤT BẠI (0 kết quả) cho câu: '{spec.query}'"
            )
        matched = any(
            h.vid == spec.expected_vid
            and h.end_ms > spec.min_start_ms
            and h.start_ms < spec.max_end_ms
            for h in resp.hits
        )
        if not matched:
            got = [(h.vid, h.start_ms, h.end_ms) for h in resp.hits]
            raise IndexIntegrityError(
                f"Canary nhánh '{ch}' sai đích cho câu '{spec.query}': kỳ vọng {spec.expected_vid} "
                f"[{spec.min_start_ms}, {spec.max_end_ms}), nhận {got}"
            )
        messages.append(
            f"[OK] Canary {ch.upper()}: '{spec.query}' -> {resp.hits[0].vid} "
            f"[{resp.hits[0].start_ms}, {resp.hits[0].end_ms})"
        )
    return messages


def main() -> None:
    parser = argparse.ArgumentParser(description="Kiểm định toàn vẹn chỉ mục và câu Canary từng nhánh")
    parser.add_argument("--index", required=True, help="Thư mục chỉ mục cần kiểm tra")
    parser.add_argument("--canary", required=False, help="Tệp JSON định nghĩa các câu Canary")
    args = parser.parse_args()

    store = IndexStore.open(args.index, verify_hashes=True)
    print(f"[OK] Mở chỉ mục '{store.version}' thành công: {store.manifest['counts']}")

    if args.canary:
        raw_items = json.loads(Path(args.canary).read_text(encoding="utf-8"))
        specs = [CanaryCheckSpec(**item) for item in raw_items]
        enc: QueryEncoderProtocol | None = None
        if any(s.channel.lower() == "image" for s in specs):
            enc_id = str(store.manifest["encoder_id"])
            if enc_id.startswith("mock/"):
                enc = DeterministicBagEncoder(dim=store.dim, encoder_id=enc_id)
            else:
                enc = Siglip2Encoder(model_id=enc_id)
        for line in run_canary_checks(store, specs, image_encoder=enc):
            print(line)


if __name__ == "__main__":
    main()
