"""Bộ bọc mô hình (lazy import) cho GPU 8 GB VRAM và bộ mã hóa giả lập tất định cho kiểm thử CPU.

Các thư viện nặng (`torch`, `transformers`, `silero_vad`, `scenedetect`) chỉ được import khi cần
để `sir.evaluate`, `sir.check` và `pytest` chạy nhanh trên CPU.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from sir.storage import RawEvidenceRecord, ShotRecord
from sir.vietnamese import extract_syllables, fold_vietnamese_ascii, normalize_nfc_lower


SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-224"
SIGLIP2_SO400M_MODEL_ID = "google/siglip2-so400m-patch14-384"
DEFAULT_TEXT_EMBED_ID = "dangvantuan/vietnamese-document-embedding"
PHOWHISPER_CT2_MODEL_ID = "mad1999/pho-whisper-small-ct2"
PHOWHISPER_MODEL_ID = "vinai/PhoWhisper-small"
FALLBACK_WHISPER_MODEL_ID = "openai/whisper-small"


def l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return (arr / max(norm, 1e-12)).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def decode_base64_image(data: str, *, max_bytes: int = 10 * 1024 * 1024) -> Any:
    """Giải mã ảnh base64 (hỗ trợ cả chuỗi thuần và `data:image/...;base64,...`) thành ảnh PIL RGB."""
    from PIL import Image

    raw_str = data.strip()
    if "," in raw_str and raw_str.lower().startswith("data:image"):
        raw_str = raw_str.split(",", 1)[1].strip()
    try:
        blob = base64.b64decode(raw_str, validate=True)
    except Exception as exc:
        raise ValueError(f"Chuỗi base64 ảnh không hợp lệ: {exc}") from exc
    if not blob or len(blob) > max_bytes:
        raise ValueError(f"Kích thước ảnh vượt giới hạn cho phép (<= {max_bytes // (1024 * 1024)} MB)")
    try:
        with Image.open(io.BytesIO(blob)) as im:
            return im.convert("RGB").copy()
    except Exception as exc:
        raise ValueError(f"Không đọc được định dạng ảnh đầu vào: {exc}") from exc


class QueryEncoderProtocol(Protocol):
    """Giao diện chung cho tháp mã hóa văn bản truy vấn lúc phục vụ trực tuyến."""

    @property
    def encoder_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode_query(self, text: str) -> np.ndarray: ...


class TextSemanticEncoderProtocol(Protocol):
    """Giao diện nhúng câu tiếng Việt cho nhánh ngữ nghĩa lời thoại."""

    @property
    def model_id(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def encode_texts(self, texts: list[str]) -> np.ndarray: ...


class Siglip2Encoder:
    """Mã hóa khung hình và câu truy vấn bằng SigLIP 2 (hỗ trợ cả Base 768d và SO400M-384 1152d).

    Lưu ý: `Siglip2TextConfig` gốc đặt `max_length` rất lớn nên bắt buộc truyền tường minh
    `padding="max_length", max_length=64, truncation=True` và chuẩn hóa NFC + chữ thường.
    """

    def __init__(self, model_id: str = SIGLIP2_MODEL_ID, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self._model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = self.device.startswith("cuda") and any(
            tag in model_id.lower() for tag in ("so400m", "large", "giant")
        )
        self._dtype = torch.float16 if use_fp16 else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id, use_fast=False)
        self.model = AutoModel.from_pretrained(model_id, dtype=self._dtype).to(self.device)
        self.model.eval()
        vis_cfg = getattr(self.model.config, "vision_config", None)
        txt_cfg = getattr(self.model.config, "text_config", None)
        self._dim = int(
            getattr(vis_cfg, "hidden_size", 0)
            or getattr(txt_cfg, "hidden_size", 0)
            or 768
        )

    @property
    def encoder_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_queries([text])[0]

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        norm_texts = [normalize_nfc_lower(t) for t in texts]
        inputs = self.processor(
            text=norm_texts,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {
            k: (v.to(self.device, dtype=self._dtype) if torch.is_floating_point(v) else v.to(self.device))
            for k, v in inputs.items()
        }
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs)
        arr = feats.detach().cpu().numpy().astype(np.float32)
        if arr.shape[-1] != self._dim:
            raise RuntimeError(f"SigLIP 2 trả chiều {arr.shape[-1]} != {self._dim}")
        return l2_normalize_rows(arr)

    def encode_pil_images(self, images: list[Any], batch_size: int = 16) -> np.ndarray:
        torch = self._torch
        if not images:
            return np.zeros((0, self._dim), dtype=np.float32)
        eff_batch = min(batch_size, 8) if self._dim >= 1024 else batch_size
        chunks: list[np.ndarray] = []
        for start in range(0, len(images), eff_batch):
            batch_imgs = [im.convert("RGB") for im in images[start : start + eff_batch]]
            inputs = self.processor(images=batch_imgs, return_tensors="pt")
            inputs = {
                k: (v.to(self.device, dtype=self._dtype) if torch.is_floating_point(v) else v.to(self.device))
                for k, v in inputs.items()
            }
            with torch.no_grad():
                feats = self.model.get_image_features(**inputs)
            arr = feats.detach().cpu().numpy().astype(np.float32)
            if arr.shape[-1] != self._dim:
                raise RuntimeError(f"SigLIP 2 image features chiều {arr.shape[-1]} != {self._dim}")
            chunks.append(l2_normalize_rows(arr))
        return np.vstack(chunks)

    def encode_images(self, image_paths: list[Path], batch_size: int = 32) -> np.ndarray:
        from PIL import Image

        eff_batch = min(batch_size, 8) if self._dim >= 1024 else batch_size
        chunks: list[np.ndarray] = []
        for start in range(0, len(image_paths), eff_batch):
            batch_files = image_paths[start : start + eff_batch]
            pil_imgs = [Image.open(p).convert("RGB") for p in batch_files]
            try:
                chunks.append(self.encode_pil_images(pil_imgs, batch_size=eff_batch))
            finally:
                for im in pil_imgs:
                    im.close()
        if not chunks:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack(chunks)


class VietnameseTextEncoder:
    """Nhúng câu tiếng Việt bằng mean-pooling chuẩn hóa L2 (`dangvantuan/vietnamese-document-embedding`)."""

    def __init__(self, model_id: str = DEFAULT_TEXT_EMBED_ID, device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self._model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_id, trust_remote_code=True).to(self.device)
        self.model.eval()
        self._dim = int(self.model.config.hidden_size)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._dim

    def encode_texts(
        self, texts: list[str], batch_size: int = 32, *, is_query: bool = False
    ) -> np.ndarray:
        torch = self._torch
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        e5_prefix = ("query: " if is_query else "passage: ") if "e5" in self._model_id.lower() else ""
        out: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = [f"{e5_prefix}{normalize_nfc_lower(t)}" for t in texts[i : i + batch_size]]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            with torch.no_grad():
                model_out = self.model(**encoded)
                token_emb = model_out.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
                pooled = (token_emb * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            out.append(l2_normalize_rows(pooled.detach().cpu().numpy().astype(np.float32)))
        return np.vstack(out)


@dataclass(frozen=True)
class VadChunk:
    start_ms: int
    end_ms: int


def plan_vad_segments_with_overlap(
    raw_speech_spans_ms: list[tuple[int, int]],
    *,
    min_silence_ms: int = 300,
    target_max_ms: int = 8000,
    hard_cap_ms: int = 10000,
    overlap_ms: int = 1000,
    audio_stream_start_ms: int = 0,
) -> list[VadChunk]:
    """Gộp các đoạn tiếng nói gần nhau dưới `300 ms` (tối đa `8 giây`); nếu đoạn nói kéo dài quá `10 giây`
    thì cắt gối đầu `1 giây` để tránh đứt từ ở ranh giới và cộng bù `audio_stream_start_ms` từ `ffprobe`.
    """
    if not raw_speech_spans_ms:
        return []
    spans = sorted((max(0, s), max(s + 1, e)) for s, e in raw_speech_spans_ms if e > s)
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and (s - merged[-1][1] < min_silence_ms) and (e - merged[-1][0] <= target_max_ms):
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    chunks: list[VadChunk] = []
    step = max(1000, hard_cap_ms - overlap_ms)
    for s, e in merged:
        if (e - s) <= hard_cap_ms:
            chunks.append(
                VadChunk(start_ms=s + audio_stream_start_ms, end_ms=e + audio_stream_start_ms)
            )
        else:
            cur = s
            while cur < e:
                seg_end = min(cur + hard_cap_ms, e)
                chunks.append(
                    VadChunk(
                        start_ms=cur + audio_stream_start_ms,
                        end_ms=seg_end + audio_stream_start_ms,
                    )
                )
                if seg_end >= e:
                    break
                cur += step
    return chunks


def read_wav_mono_16k_float32(wav_path: Path) -> np.ndarray:
    """Đọc tệp WAV PCM 16-bit mono 16 kHz sang mảng `float32` trong `[-1, 1]` bằng thư viện chuẩn `wave`."""
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        if n_channels != 1 or sampwidth != 2 or framerate != 16000:
            raise ValueError(
                f"WAV phải là mono 16-bit 16kHz, nhận channels={n_channels}, width={sampwidth}, rate={framerate}"
            )
        raw_bytes = wf.readframes(wf.getnframes())
    pcm16 = np.frombuffer(raw_bytes, dtype=np.int16)
    return (pcm16.astype(np.float32) / 32768.0).copy()


class SileroPhoWhisperTranscriber:
    """Nhánh Lời nói (ASR): `silero-vad` cắt đoạn 3–8 giây (gối 1s ở trần 10s) + `PhoWhisper-small`.

    Ưu tiên chạy engine CTranslate2 (`faster-whisper` MIT + `mad1999/pho-whisper-small-ct2` BSD-3-Clause,
    không khóa cổng HF_TOKEN, nhanh gấp 4 lần Transformers, `beam_size=3`); tự động hỗ trợ cả nhánh
    Transformers (`vinai/PhoWhisper-small` hoặc `openai/whisper-small`) kèm `attention_mask` tường minh.
    """

    def __init__(self, model_id: str = PHOWHISPER_CT2_MODEL_ID, device: str | None = None) -> None:
        import io
        import silero_vad
        from silero_vad import get_speech_timestamps
        import torch

        self._torch = torch
        self._get_speech_timestamps = get_speech_timestamps
        jit_file = Path(silero_vad.__file__).resolve().parent / "data" / "silero_vad.jit"
        self.vad_model = torch.jit.load(io.BytesIO(jit_file.read_bytes()), map_location="cpu")
        self.vad_model.eval()

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.loaded_model_id = model_id
        self._backend = "transformers"
        self._ct2_model = None

        use_ct2 = "ct2" in model_id.lower() or "faster-whisper" in model_id.lower()
        if use_ct2:
            try:
                from faster_whisper import WhisperModel

                ct2_dev = "cuda" if self.device.startswith("cuda") else "cpu"
                c_type = "float16" if ct2_dev == "cuda" else "int8"
                self._ct2_model = WhisperModel(model_id, device=ct2_dev, compute_type=c_type)
                self._backend = "ct2"
                return
            except Exception:
                # Nếu thiếu faster-whisper hoặc lỗi tải CT2 thì rơi an toàn về Transformers
                if model_id == PHOWHISPER_CT2_MODEL_ID:
                    model_id = FALLBACK_WHISPER_MODEL_ID
                    self.loaded_model_id = model_id

        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id, torch_dtype=self.dtype
            ).to(self.device)
        except OSError as exc:
            if "gated repo" in str(exc).lower() or "401" in str(exc):
                # Tự chuyển sang bản PhoWhisper-small CTranslate2 không khóa cổng nếu người dùng truyền vinai/PhoWhisper-small mà chưa đặt HF_TOKEN
                try:
                    from faster_whisper import WhisperModel

                    ct2_dev = "cuda" if self.device.startswith("cuda") else "cpu"
                    c_type = "float16" if ct2_dev == "cuda" else "int8"
                    self._ct2_model = WhisperModel(
                        PHOWHISPER_CT2_MODEL_ID, device=ct2_dev, compute_type=c_type
                    )
                    self.loaded_model_id = PHOWHISPER_CT2_MODEL_ID
                    self._backend = "ct2"
                    return
                except Exception:
                    pass
                raise PermissionError(
                    f"Kho Hugging Face '{model_id}' yêu cầu xác thực tài khoản (Gated Repo). "
                    f"Hãy truyền --asr-model {PHOWHISPER_CT2_MODEL_ID} (PhoWhisper-small CT2 mở) "
                    f"hoặc đặt biến môi trường HF_TOKEN."
                ) from exc
            raise
        self.model.eval()

    def transcribe_wav(
        self,
        wav_path: Path,
        vid: str,
        audio_stream_start_ms: int = 0,
        *,
        language: str | None = "vi",
    ) -> list[RawEvidenceRecord]:
        torch = self._torch
        audio = read_wav_mono_16k_float32(wav_path)
        if audio.size < 1600:
            return []

        wav_tensor = torch.from_numpy(audio)
        ts_list = self._get_speech_timestamps(
            wav_tensor,
            self.vad_model,
            sampling_rate=16000,
            min_silence_duration_ms=300,
            min_speech_duration_ms=250,
        )
        raw_spans = [
            (int(round(item["start"] * 1000.0 / 16000.0)), int(round(item["end"] * 1000.0 / 16000.0)))
            for item in ts_list
        ]
        vad_chunks = plan_vad_segments_with_overlap(
            raw_spans,
            min_silence_ms=300,
            target_max_ms=8000,
            hard_cap_ms=10000,
            overlap_ms=1000,
            audio_stream_start_ms=audio_stream_start_ms,
        )

        lang_arg = None if (language is None or language.strip().lower() == "auto") else language.strip().lower()
        records: list[RawEvidenceRecord] = []
        for ch in vad_chunks:
            local_s = max(0, ch.start_ms - audio_stream_start_ms)
            local_e = max(local_s + 100, ch.end_ms - audio_stream_start_ms)
            s_idx = int(local_s * 16)
            e_idx = min(audio.size, int(local_e * 16))
            segment = audio[s_idx:e_idx]
            if segment.size < 1600:
                continue

            # Chuẩn hóa biên độ đỉnh nhẹ giúp Whisper nghe rõ cả đoạn thu nhỏ tiếng
            peak = float(np.max(np.abs(segment)))
            if 1e-4 < peak < 0.25:
                segment = np.clip(segment * (0.5 / peak), -1.0, 1.0).astype(np.float32)

            detected_lang = lang_arg or ""
            if self._backend == "ct2" and self._ct2_model is not None:
                segs, info = self._ct2_model.transcribe(
                    segment,
                    language=lang_arg,
                    beam_size=3,
                    condition_on_previous_text=False,
                    vad_filter=False,
                )
                text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
                if not detected_lang and getattr(info, "language", None):
                    detected_lang = str(info.language)
            else:
                inputs = self.processor(
                    segment,
                    sampling_rate=16000,
                    return_attention_mask=True,
                    return_tensors="pt",
                )
                input_features = inputs.input_features.to(device=self.device, dtype=self.dtype)
                attn_mask = (
                    inputs.attention_mask.to(device=self.device)
                    if "attention_mask" in inputs
                    else None
                )
                gen_kwargs: dict[str, Any] = {
                    "attention_mask": attn_mask,
                    "task": "transcribe",
                    "num_beams": 3,
                    "max_new_tokens": 128,
                }
                if lang_arg:
                    gen_kwargs["language"] = lang_arg
                with torch.no_grad():
                    pred_ids = self.model.generate(input_features, **gen_kwargs)
                text = self.processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()

            if text:
                records.append(
                    RawEvidenceRecord(
                        vid=vid,
                        kind="ASR",
                        start_ms=ch.start_ms,
                        end_ms=ch.end_ms,
                        raw_text=text,
                        lang=detected_lang,
                    )
                )
        return records


def detect_shots_pyscenedetect(
    video_path: Path, vid: str, duration_ms: int, threshold: float = 27.0
) -> list[ShotRecord]:
    """Tách vết cắt chuyển cảnh bằng `PySceneDetect`; lùi về `[0, duration_ms)` nếu video liền một cảnh."""
    try:
        from scenedetect import ContentDetector, detect
    except ImportError:
        return [ShotRecord(vid=vid, start_ms=0, end_ms=duration_ms)]

    scene_list = detect(str(video_path), ContentDetector(threshold=threshold))
    if not scene_list:
        return [ShotRecord(vid=vid, start_ms=0, end_ms=duration_ms)]

    records: list[ShotRecord] = []
    for start_tc, end_tc in scene_list:
        s_ms = max(0, int(round(start_tc.get_seconds() * 1000)))
        e_ms = min(duration_ms, int(round(end_tc.get_seconds() * 1000)))
        if e_ms > s_ms:
            records.append(ShotRecord(vid=vid, start_ms=s_ms, end_ms=e_ms))
    return records or [ShotRecord(vid=vid, start_ms=0, end_ms=duration_ms)]


def refine_ocr_records_with_vietocr(
    records: list[RawEvidenceRecord],
    thumbs_dir: Path,
    *,
    model_name: str = "vgg_seq2seq",
    device: str | None = None,
    batch_size: int = 32,
) -> list[RawEvidenceRecord]:
    """Dùng hộp giới hạn `bbox` tỉ lệ `[0, 1]` từ `PP-OCRv5_mobile_det` kết hợp bộ đọc tiếng Việt
    `VietOCR` (`Apache-2.0`, chạy `predict_batch` trên GPU RTX 2070) để nhận dạng 100% nguyên âm dấu kép.
    """
    if not records:
        return records
    try:
        from PIL import Image
        import torch
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor
    except ImportError:
        return [r for r in records if r.raw_text != "__DET_ONLY__"]

    cfg = Cfg.load_config_from_name(model_name)
    cfg["device"] = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg["cnn"]["pretrained"] = False
    persistent_weight = Path.home() / ".cache" / "vietocr" / f"{model_name}.pth"
    if persistent_weight.is_file():
        cfg["weights"] = str(persistent_weight)
    predictor = Predictor(cfg)

    # Mở mỗi ảnh khung hình gốc đúng 1 lần để cắt toàn bộ các hộp chữ thuộc khung đó
    by_frame: dict[tuple[str, int], list[int]] = {}
    for idx, rec in enumerate(records):
        if rec.kind == "OCR" and rec.bbox and len(rec.bbox) == 4:
            by_frame.setdefault((rec.vid, rec.start_ms), []).append(idx)

    crops: list[tuple[int, object]] = []
    for (vid, start_ms), rec_indices in by_frame.items():
        sec_idx = max(0, start_ms // 1000)
        img_path = thumbs_dir / f"{vid}_{sec_idx:04d}.jpg"
        if not img_path.is_file():
            img_path = thumbs_dir / f"{vid}_{start_ms:07d}ms.jpg"
        if not img_path.is_file():
            continue
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            w_px, h_px = rgb.width, rgb.height
            for r_i in rec_indices:
                bbox = records[r_i].bbox
                assert bbox is not None
                x1 = max(0, int(round(bbox[0] * w_px)) - 4)
                y1 = max(0, int(round(bbox[1] * h_px)) - 4)
                x2 = min(w_px, int(round(bbox[2] * w_px)) + 4)
                y2 = min(h_px, int(round(bbox[3] * h_px)) + 4)
                if (x2 - x1) >= 10 and (y2 - y1) >= 10:
                    crops.append((r_i, rgb.crop((x1, y1, x2, y2))))

    recognized_texts: dict[int, str] = {}
    for b_start in range(0, len(crops), batch_size):
        chunk = crops[b_start : b_start + batch_size]
        pil_list = [c[1] for c in chunk]
        try:
            texts = predictor.predict_batch(pil_list)
        except Exception:
            texts = [predictor.predict(im_c) for im_c in pil_list]
        for (r_i, im_c), txt in zip(chunk, texts):
            recognized_texts[r_i] = str(txt).strip()
            im_c.close()  # type: ignore[attr-defined]

    refined: list[RawEvidenceRecord] = []
    for idx, rec in enumerate(records):
        if idx in recognized_texts:
            vi_text = recognized_texts[idx]
            if len(vi_text) >= 2:
                refined.append(
                    RawEvidenceRecord(
                        vid=rec.vid,
                        kind="OCR",
                        start_ms=rec.start_ms,
                        end_ms=rec.end_ms,
                        raw_text=vi_text,
                        conf=rec.conf,
                        bbox=rec.bbox,
                    )
                )
        elif rec.raw_text != "__DET_ONLY__" and len(rec.raw_text.strip()) >= 2:
            refined.append(rec)
    return refined


class DeterministicBagEncoder:
    """Bộ mã hóa băm ngữ nghĩa tất định (0 MB trọng số) dùng cho kiểm thử tự động `pytest` và CI.

    Biểu diễn văn bản/mô tả cảnh thành tổng véc-tơ đơn vị chuẩn hóa L2 theo từng âm tiết đã gấp dấu
    và nhóm đồng nghĩa tiếng Việt mẫu, cho phép kiểm thử đầy đủ tích vô hướng, RRF, DANTE DP và Rocchio.
    """

    SYNONYM_CANONICAL: dict[str, str] = {
        "bus": "buyt",
        "ly": "coc",
        "thanh": "dong",
        "toan": "phi",
        "tien": "phi",
        "hoan": "xong",
        "tat": "xong",
        "nop": "dong",
    }

    def __init__(self, dim: int = 64, encoder_id: str = "mock/deterministic-bag-64") -> None:
        self._dim = dim
        self._encoder_id = encoder_id

    @property
    def encoder_id(self) -> str:
        return self._encoder_id

    @property
    def model_id(self) -> str:
        return self._encoder_id

    @property
    def dim(self) -> int:
        return self._dim

    def encode_query(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        syllables = [fold_vietnamese_ascii(s) for s in extract_syllables(text)]
        if not syllables:
            vec[0] = 1.0
            return vec
        for syl in syllables:
            canon = self.SYNONYM_CANONICAL.get(syl, syl)
            digest = hashlib.blake2b(canon.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self._dim
            sign = 1.0 if (digest[4] % 2 == 0) else -1.0
            vec[idx] += sign
        if float(np.linalg.norm(vec)) < 1e-8:
            vec[0] = 1.0
        return l2_normalize_rows(vec)

    def encode_texts(self, texts: list[str], *, is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return np.vstack([self.encode_query(t) for t in texts])

    def encode_pil_images(self, images: list[Any], batch_size: int = 16) -> np.ndarray:
        """Mã hóa ảnh PIL tất định theo 3 dải kênh màu R/G/B và lưới không gian phục vụ kiểm thử CPU."""
        if not images:
            return np.zeros((0, self._dim), dtype=np.float32)
        rows: list[np.ndarray] = []
        band = max(1, self._dim // 3)
        for im in images:
            arr = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32)  # (8, 8, 3)
            norm = (arr - 127.5) / 127.5
            vec = np.zeros(self._dim, dtype=np.float32)
            for ch in range(3):
                ch_flat = norm[:, :, ch].reshape(-1)
                offset = ch * band
                width = (self._dim - offset) if ch == 2 else band
                for i, val in enumerate(ch_flat):
                    vec[offset + (i % width)] += float(val)
            if float(np.linalg.norm(vec)) < 1e-8:
                vec[0] = 1.0
            rows.append(l2_normalize_rows(vec))
        return np.vstack(rows)
