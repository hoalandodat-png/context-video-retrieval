"""Khởi tạo kho Demo 60 giây tách biệt (`index/demo-smoke`) và mở giao diện Web tại http://127.0.0.1:8000.

Giúp chạy trải nghiệm ngay toàn bộ giao diện tìm kiếm, dải phim ngữ cảnh ±4s, tua HTTP 206,
so sánh 2 đoạn cạnh nhau và tinh chỉnh hội thoại KIS-C trước khi quay video thật V01–V30.
Hoàn toàn tách rời khỏi `data/dev.csv`, `data/test.csv`, `index/dev-v1` và `index/test-v1`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn

from scripts.generate_smoke_media import generate_synthetic_60s_mp4
from sir.api import create_app
from sir.encoders import DeterministicBagEncoder, detect_shots_pyscenedetect
from sir.ingest import extract_frames_1fps_with_pts, probe_media_info
from sir.storage import FrameRecord, RawEvidenceRecord, VideoRecord, build_index_atomic, sha256_file


def prepare_demo_environment(project_root: Path) -> tuple[Path, Path]:
    demo_data = project_root / "data" / "demo_smoke"
    demo_index = project_root / "index" / "demo-smoke"
    mp4_v01 = demo_data / "playback" / "V01.mp4"

    if not mp4_v01.is_file():
        print("[1/3] Đang tạo video MP4 mẫu 60 giây (H.264 CFR -g 30 +faststart)...")
        generate_synthetic_60s_mp4(mp4_v01, duration_sec=60)

    info = probe_media_info(mp4_v01)
    print("[2/3] Đang trích 60 khung hình 1 fps và tách biên cảnh PySceneDetect...")
    extracted = extract_frames_1fps_with_pts(mp4_v01, "V01", demo_data / "thumbs")
    shots = detect_shots_pyscenedetect(mp4_v01, "V01", info.duration_ms)

    enc = DeterministicBagEncoder(dim=64)
    frames = [FrameRecord("V01", pts, rel_name) for _, pts, rel_name in extracted]
    captions = []
    for fr in frames:
        if 34_000 <= fr.pts_ms < 38_000:
            captions.append("mở sổ xanh trên bàn học")
        elif 41_000 <= fr.pts_ms < 46_000:
            captions.append("kẹp tờ giấy vàng vào sổ")
        else:
            captions.append("khung cảnh bàn học tĩnh")
    frame_vecs = enc.encode_texts(captions)

    evidences = [
        RawEvidenceRecord("V01", "ASR", 4_000, 8_000, "Chiều nay mình học hình học."),
        RawEvidenceRecord(
            "V01", "OCR", 12_000, 16_000, "ĐỀ SỐ 12", conf=0.98, bbox=[0.25, 0.30, 0.75, 0.61]
        ),
        RawEvidenceRecord(
            "V01", "OCR", 18_000, 22_000, "LỊCH ÔN TẬP", conf=0.98, bbox=[0.25, 0.30, 0.75, 0.61]
        ),
    ]
    asr_vecs = enc.encode_texts([e.raw_text for e in evidences if e.kind == "ASR"])

    print("[3/3] Đang đóng gói nguyên tử chỉ mục mẫu index/demo-smoke...")
    build_index_atomic(
        demo_index,
        version="demo-smoke",
        split="dev",
        encoder_id=enc.encoder_id,
        videos=[
            VideoRecord(
                vid="V01",
                rel_path="playback/V01.mp4",
                duration_ms=info.duration_ms,
                source_group="SG_DEMO_SMOKE",
                split="dev",
                rights="Video mau tong hop tu dong de thu giao dien",
                sha256=sha256_file(mp4_v01),
            )
        ],
        frames=frames,
        frame_vectors=frame_vecs,
        evidences=evidences,
        shots=shots,
        text_encoder_id=enc.model_id,
        asr_text_vectors=asr_vecs,
    )
    return demo_index, demo_data


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy ngay bản Demo Web cục bộ tại http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--prepare-only", action="store_true", help="Chỉ tạo dữ liệu & chỉ mục demo rồi thoát")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    idx_dir, data_dir = prepare_demo_environment(root)

    print("\n======================================================================")
    print(f" SẴN SÀNG! Mở trình duyệt tại: http://{args.host}:{args.port}")
    print(" Các câu tiếng Việt mẫu bạn có thể gõ thử ngay trên giao diện:")
    print('   1) Câu 2 hành động thuận : Mở sổ xanh trên bàn học rồi kẹp tờ giấy vàng vào sổ')
    print('   2) Câu đảo ngược (từ chối): Kẹp tờ giấy vàng vào sổ trước khi mở sổ xanh trên bàn học')
    print('   3) Câu thẻ chữ OCR        : Tìm đoạn hiện thẻ "ĐỀ SỐ 12"')
    print('   4) Câu âm đổi số (từ chối): Tìm đoạn hiện thẻ "ĐỀ SỐ 15"')
    print('   5) Câu lời thoại ASR      : Chiều nay học hình học')
    print(" (Nhấn Ctrl + C trong cửa sổ PowerShell để dừng máy chủ)")
    print("======================================================================\n")

    if args.prepare_only:
        return

    app = create_app(index_dir=idx_dir, data_root=data_dir)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
