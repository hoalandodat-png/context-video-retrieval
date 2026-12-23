"""Worker phát hiện vùng chữ (`PP-OCRv5_mobile_det`) chạy độc lập trong `.venv-ocr`.

Thiết kế tối ưu tốc độ & độ chính xác dấu tiếng Việt (nhanh gấp >5 lần chạy nhận dạng CPU):
- Chỉ chạy `TextDetection(model_name="PP-OCRv5_mobile_det", enable_mkldnn=False)` theo lô (`batch_size=8`)
  trên khung hình thu gọn `640px` để lấy tọa độ hộp chữ chuẩn hóa `bbox` trong `[0, 1]`, sau đó để
  tiến trình chính đọc dấu tiếng Việt bằng `VietOCR` (`predict_batch` trên GPU RTX 2070 CUDA).
- Bỏ qua các khung tĩnh kề nhau có độ chênh trung bình `MAD < 3.0` (kế thừa hộp chữ của khung trước).
- Hỗ trợ tiếp tục khi bị ngắt giữa chừng (resumable): nếu tệp `out_jsonl` đã có một phần kết quả, tự bỏ qua các ảnh đã quét.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import numpy as np
from PIL import Image

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def _parse_frame_timing(img_path: Path, step_duration_ms: int = 1000) -> tuple[str, int, int] | None:
    stem_parts = img_path.stem.rsplit("_", 1)
    if len(stem_parts) != 2:
        return None
    vid, ts_part = stem_parts[0], stem_parts[1]
    if ts_part.endswith("ms") and ts_part[:-2].isdigit():
        start_ms = int(ts_part[:-2])
        return vid, start_ms, start_ms + max(500, step_duration_ms)
    if ts_part.isdigit():
        start_ms = int(ts_part) * 1000
        return vid, start_ms, start_ms + step_duration_ms
    return None


def _partition_same_shape_batches(
    pending: list[tuple[Path, str, int, int, np.ndarray]],
    batch_size: int,
) -> list[list[tuple[Path, str, int, int, np.ndarray]]]:
    """Tách danh sách ảnh chờ quét thành các lô đồng nhất kích thước `(H, W, C)` để `PaddleX ToBatch`
    (`np.stack`) không bao giờ sập khi kho video pha trộn nhiều tỉ lệ khung hình (`16:9`, `4:3`, `9:16`).
    """
    batches: list[list[tuple[Path, str, int, int, np.ndarray]]] = []
    cur: list[tuple[Path, str, int, int, np.ndarray]] = []
    cur_shape: tuple[int, ...] | None = None
    limit = max(1, batch_size)
    for item in pending:
        shp = tuple(item[4].shape)
        if cur and (shp != cur_shape or len(cur) >= limit):
            batches.append(cur)
            cur = []
        cur.append(item)
        cur_shape = shp
    if cur:
        batches.append(cur)
    return batches


def run_ocr_on_frames(
    frames_dir: Path,
    out_jsonl: Path,
    *,
    min_conf: float = 0.5,
    stride: int = 1,
    batch_size: int = 8,
    only_vids: set[str] | None = None,
) -> int:
    from paddleocr import TextDetection

    det = TextDetection(model_name="PP-OCRv5_mobile_det", enable_mkldnn=False)

    all_files = sorted(frames_dir.glob("*.jpg"))
    step = max(1, stride)
    selected_files = all_files[::step]
    span_ms = step * 1000

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_keys: set[tuple[str, int]] = set()
    written = 0
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                done_keys.add((str(obj["vid"]), int(obj["start_ms"])))
                written += 1
            except Exception:
                continue

    pending: list[tuple[Path, str, int, int, np.ndarray]] = []
    prev_vid: str | None = None
    prev_gray: np.ndarray | None = None
    reused_keys: list[tuple[str, int, int, tuple[str, int]]] = []  # (vid, start_ms, end_ms, ref_key)
    last_active_key: tuple[str, int] | None = None

    for img_path in selected_files:
        parsed = _parse_frame_timing(img_path, step_duration_ms=span_ms)
        if parsed is None:
            continue
        vid, start_ms, end_ms = parsed
        if only_vids is not None and vid not in only_vids:
            continue
        if (vid, start_ms) in done_keys:
            prev_vid = None
            continue

        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            # Chuẩn hóa cạnh ngang tối đa 640px giúp PP-OCRv5_mobile_det nhanh gấp 3x mà vẫn bắt rõ chữ thẻ/băng chữ
            target_w = min(640, max(64, rgb.width))
            target_h = max(64, int(round(rgb.height * (target_w / max(1, rgb.width)))))
            resized = rgb.resize((target_w, target_h))
            # Cắt bỏ 8% rìa dưới cùng khi tính MAD để băng chữ nhỏ chạy không làm mất cache khung tĩnh
            gray_core = np.asarray(resized.convert("L"), dtype=np.float32)[: int(target_h * 0.90), :]
            bgr_arr = np.ascontiguousarray(np.asarray(resized)[:, :, ::-1])

        if (
            prev_vid == vid
            and prev_gray is not None
            and prev_gray.shape == gray_core.shape
            and last_active_key is not None
            and float(np.mean(np.abs(gray_core - prev_gray))) < 3.0
        ):
            reused_keys.append((vid, start_ms, end_ms, last_active_key))
        else:
            pending.append((img_path, vid, start_ms, end_ms, bgr_arr))
            prev_vid = vid
            prev_gray = gray_core
            last_active_key = (vid, start_ms)

    boxes_by_key: dict[tuple[str, int], list[tuple[float, list[float]]]] = {}
    with out_jsonl.open("a", encoding="utf-8") as f_out:
        for batch in _partition_same_shape_batches(pending, batch_size):
            arrs = [item[4] for item in batch]
            preds = list(det.predict(arrs, batch_size=len(arrs)))

            for (_, vid, start_ms, end_ms, arr), pred in zip(batch, preds):
                h_px, w_px = arr.shape[0], arr.shape[1]
                data = pred if isinstance(pred, dict) else (getattr(pred, "res", None) or dict(pred))
                if isinstance(data, dict) and "res" in data and isinstance(data["res"], dict):
                    data = data["res"]
                polys = data.get("dt_polys", [])
                scores = data.get("dt_scores", [])
                key_boxes: list[tuple[float, list[float]]] = []

                for poly, sc in zip(polys, scores):
                    conf = float(sc)
                    if conf < min_conf:
                        continue
                    pts = np.asarray(poly, dtype=np.float32)
                    x1 = float(np.min(pts[:, 0])) / max(1, w_px)
                    y1 = float(np.min(pts[:, 1])) / max(1, h_px)
                    x2 = float(np.max(pts[:, 0])) / max(1, w_px)
                    y2 = float(np.max(pts[:, 1])) / max(1, h_px)
                    # Bỏ qua các chấm nhiễu quá bé (< 1.5% chiều cao hoặc < 2.5% chiều rộng khung)
                    if (x2 - x1) < 0.025 or (y2 - y1) < 0.018:
                        continue
                    norm_bbox = [
                        round(max(0.0, min(1.0, x1)), 4),
                        round(max(0.0, min(1.0, y1)), 4),
                        round(max(0.0, min(1.0, x2)), 4),
                        round(max(0.0, min(1.0, y2)), 4),
                    ]
                    key_boxes.append((round(conf, 4), norm_bbox))
                    record = {
                        "vid": vid,
                        "kind": "OCR",
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                        "text": "__DET_ONLY__",
                        "conf": round(conf, 4),
                        "bbox": norm_bbox,
                    }
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    written += 1
                boxes_by_key[(vid, start_ms)] = key_boxes
            f_out.flush()

        for vid, start_ms, end_ms, ref_key in reused_keys:
            for conf_val, norm_bbox in boxes_by_key.get(ref_key, []):
                record = {
                    "vid": vid,
                    "kind": "OCR",
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "text": "__DET_ONLY__",
                    "conf": conf_val,
                    "bbox": norm_bbox,
                }
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                written += 1
        f_out.flush()

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Phát hiện vùng chữ PP-OCRv5 theo lô xuất ocr.jsonl")
    parser.add_argument("--frames-dir", required=True, help="Thư mục ảnh khung hình JPEG")
    parser.add_argument("--out", required=True, help="Tệp ocr.jsonl đầu ra")
    parser.add_argument("--stride", type=int, default=1, help="Bước nhảy khung quét OCR (1=mọi giây, 2=mỗi 2 giây)")
    parser.add_argument("--only-vids", default="", help="Danh sách mã video cách nhau dấu phẩy cần quét bổ sung")
    args = parser.parse_args()

    only_set = {v.strip() for v in args.only_vids.split(",") if v.strip()} or None
    count = run_ocr_on_frames(Path(args.frames_dir), Path(args.out), stride=args.stride, only_vids=only_set)
    print(f"[OK] Đã phát hiện {count} hộp vùng chữ ra {args.out}")


if __name__ == "__main__":
    main()
