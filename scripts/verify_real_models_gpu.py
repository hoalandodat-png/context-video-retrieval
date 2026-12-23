"""Tải cache ngoại tuyến và kiểm chứng thực tế cả 4 mô hình AI trên NVIDIA GeForce RTX 2070 8 GB:
1. `google/siglip2-base-patch16-224` (Apache-2.0, Hình ảnh & Câu tiếng Việt 768d)
2. `silero-vad` + `vinai/PhoWhisper-small` (MIT / BSD-3-Clause, Nhận dạng lời nói tiếng Việt)
3. `PaddleOCR 3.8 / PP-OCRv5` (`lang="vi"`, Apache-2.0, chạy tách biệt trong `.venv-ocr`)
4. `dangvantuan/vietnamese-document-embedding` (Apache-2.0, Nhúng ngữ nghĩa câu thoại diễn đạt lại)
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.encoders import (
    DEFAULT_TEXT_EMBED_ID,
    FALLBACK_WHISPER_MODEL_ID,
    PHOWHISPER_MODEL_ID,
    SIGLIP2_MODEL_ID,
    Siglip2Encoder,
    SileroPhoWhisperTranscriber,
    VietnameseTextEncoder,
    refine_ocr_records_with_vietocr,
)
from sir.storage import RawEvidenceRecord


def _draw_vietnamese_card(out_jpg: Path, text: str) -> Path:
    img = Image.new("RGB", (800, 450), color=(240, 246, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle((140, 140, 660, 310), fill=(255, 255, 255), outline=(15, 118, 110), width=5)
    font = None
    for font_cand in (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ):
        if Path(font_cand).is_file():
            font = ImageFont.truetype(font_cand, 48)
            break
    draw.text((195, 195), text, fill=(12, 34, 40), font=font)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_jpg, format="JPEG", quality=95)
    return out_jpg


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    results: dict[str, object] = {}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        card_jpg = _draw_vietnamese_card(tmp_dir / "V01_0012.jpg", "LỊCH ÔN TẬP 12")

        # 1. Kiểm chứng SigLIP 2 Base trên RTX 2070
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        siglip = Siglip2Encoder(model_id=SIGLIP2_MODEL_ID)
        load_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        img_vecs = siglip.encode_images([card_jpg])
        q_vec = siglip.encode_query("tấm thẻ trắng trên bàn học")
        infer_ms = (time.perf_counter() - t0) * 1000.0
        vram_siglip_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        results["siglip2"] = {
            "model_id": SIGLIP2_MODEL_ID,
            "device": siglip.device,
            "dim": int(img_vecs.shape[1]),
            "l2_norm_img": round(float(np.linalg.norm(img_vecs[0])), 6),
            "l2_norm_query": round(float(np.linalg.norm(q_vec)), 6),
            "cosine_sample": round(float(img_vecs[0] @ q_vec), 4),
            "load_sec": round(load_s, 2),
            "infer_1img_1query_ms": round(infer_ms, 2),
            "peak_vram_mib": vram_siglip_mib,
        }
        del siglip
        gc.collect()
        torch.cuda.empty_cache()

        # 2. Kiểm chứng Silero-VAD + Whisper-small 244M trên RTX 2070
        # (nếu chưa cấu hình HF_TOKEN cho gated repo vinai/PhoWhisper-small thì đo kiến trúc tương đương openai/whisper-small MIT)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        gated_note = None
        try:
            asr = SileroPhoWhisperTranscriber(model_id=PHOWHISPER_MODEL_ID)
        except PermissionError as exc:
            gated_note = str(exc)
            asr = SileroPhoWhisperTranscriber(model_id=FALLBACK_WHISPER_MODEL_ID)
        asr_load_s = time.perf_counter() - t0
        vram_asr_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        results["silero_whisper_244m"] = {
            "loaded_model_id": asr.loaded_model_id,
            "phowhisper_gated_notice": gated_note,
            "device": asr.device,
            "load_sec": round(asr_load_s, 2),
            "peak_vram_mib": vram_asr_mib,
        }
        del asr
        gc.collect()
        torch.cuda.empty_cache()

        # 3. Kiểm chứng nhánh Hybrid Semantic ASR (V14: "Chi phí đã được thanh toán." vs câu hỏi diễn đạt lại)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        vn_emb = VietnameseTextEncoder(model_id=DEFAULT_TEXT_EMBED_ID)
        emb_load_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        vecs_3 = vn_emb.encode_texts(
            [
                "Chi phí đã được thanh toán.",          # Câu thoại gốc V14
                "Tiền mua hàng đã trả hoàn tất.",       # Câu truy vấn diễn đạt lại (0 từ trùng!)
                "Cất chiếc mũ rộng vành vào ba lô.",   # Câu nhiễu không liên quan (V28)
            ]
        )
        emb_infer_ms = (time.perf_counter() - t0) * 1000.0
        cos_paraphrase = float(vecs_3[0] @ vecs_3[1])
        cos_unrelated = float(vecs_3[0] @ vecs_3[2])
        vram_emb_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        results["vietnamese_text_embedding"] = {
            "model_id": DEFAULT_TEXT_EMBED_ID,
            "dim": vn_emb.dim,
            "load_sec": round(emb_load_s, 2),
            "encode_3_sentences_ms": round(emb_infer_ms, 2),
            "cosine_paraphrase_v14": round(cos_paraphrase, 4),
            "cosine_unrelated_v28": round(cos_unrelated, 4),
            "paraphrase_beats_unrelated": bool(cos_paraphrase > cos_unrelated + 0.15),
            "peak_vram_mib": vram_emb_mib,
        }
        del vn_emb
        gc.collect()
        torch.cuda.empty_cache()

        # 4. Kiểm chứng `.venv-ocr` PP-OCRv5 tiếng Việt đọc ảnh thật có dấu "LỊCH ÔN TẬP 12"
        ocr_py = project_root / ".venv-ocr" / "Scripts" / "python.exe"
        ocr_script = project_root / "scripts" / "ocr_worker.py"
        ocr_out = tmp_dir / "ocr.jsonl"
        t0 = time.perf_counter()
        proc = subprocess.run(
            [str(ocr_py), str(ocr_script), "--frames-dir", str(tmp_dir), "--out", str(ocr_out)],
            capture_output=True,
            text=True,
        )
        ocr_elapsed_s = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"PP-OCRv5 lỗi: {proc.stderr[-800:]}")
        ocr_rows = [
            json.loads(line)
            for line in ocr_out.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        raw_recs = [
            RawEvidenceRecord(
                vid=r["vid"],
                kind="OCR",
                start_ms=r["start_ms"],
                end_ms=r["end_ms"],
                raw_text=r["text"],
                conf=r["conf"],
                bbox=r["bbox"],
            )
            for r in ocr_rows
        ]
        t0 = time.perf_counter()
        refined_recs = refine_ocr_records_with_vietocr(raw_recs, tmp_dir)
        vietocr_ms = (time.perf_counter() - t0) * 1000.0
        results["ppocr_v5_det_plus_vietocr_rec"] = {
            "venv_isolated": True,
            "ppocr_elapsed_sec": round(ocr_elapsed_s, 2),
            "vietocr_refine_ms": round(vietocr_ms, 2),
            "ppocr_raw_latin_text": [r.raw_text for r in raw_recs],
            "vietocr_refined_text": [r.raw_text for r in refined_recs],
            "normalized_bboxes": [r.bbox for r in refined_recs],
        }

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
