"""Tạo video MP4 CFR 60 giây (`-g 30 +faststart`) phục vụ kiểm thử luồng nạp và phát lại.

Sinh video H.264 + AAC mono 16 kHz thực tế bằng Pillow + FFmpeg để thử trọn vẹn:
- FFprobe đọc thời lượng & `audio_stream_start_ms`,
- FFmpeg trích 1 ảnh/giây kèm `showinfo pts_time`,
- PySceneDetect tách vết cắt chuyển cảnh cứng (tại giây 28),
- SigLIP 2 / OCR / ASR / FastAPI HTTP 206 Byte-Range tua `<= 0,5 giây`,
- Ghi nhận RAM, VRAM GPU RTX 2070 8 GB và thời gian từng chặng.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import subprocess
import tempfile
import wave

from PIL import Image, ImageDraw

from sir.ingest import build_ffmpeg_playback_cmd, resolve_ffmpeg_binary


def generate_synthetic_60s_mp4(out_mp4: Path, duration_sec: int = 60) -> Path:
    ffmpeg_bin = resolve_ffmpeg_binary("ffmpeg")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        # 1. Tạo 60 ảnh khung 1 fps (640x360) có vết cắt cảnh rõ ở giây 28 và thẻ chữ rõ ở giây 12..16
        for sec in range(duration_sec):
            if sec < 28:
                bg = (236, 242, 245)  # Cảnh 1: Bàn học sáng
            else:
                bg = (28, 68, 82)     # Cảnh 2: Góc sổ xanh đậm (hard cut tại 28s cho PySceneDetect!)
            img = Image.new("RGB", (640, 360), color=bg)
            draw = ImageDraw.Draw(img)

            if 12 <= sec < 16:
                draw.rectangle((160, 110, 480, 220), fill=(255, 255, 255), outline=(15, 118, 110), width=4)
                draw.text((235, 152), "DE SO 12", fill=(10, 30, 36))
            elif 34 <= sec < 38:
                draw.rectangle((140, 80, 500, 280), fill=(24, 116, 205), outline=(255, 255, 255), width=3)
                draw.text((240, 170), "SO XANH MO", fill=(255, 255, 255))
            elif 41 <= sec < 46:
                draw.rectangle((140, 80, 500, 280), fill=(24, 116, 205), outline=(255, 255, 255), width=3)
                draw.rectangle((260, 110, 430, 250), fill=(245, 208, 51))
                draw.text((275, 170), "GIAY VANG", fill=(20, 20, 20))

            img.save(tmp_dir / f"f_{sec:04d}.jpg", format="JPEG", quality=90)

        # 2. Tạo luồng âm thanh WAV 16 kHz mono (có tiếng bíp mô phỏng tiếng nói ở 4..8s và khoảng lặng)
        wav_path = tmp_dir / "track.wav"
        sample_rate = 16000
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            buf = bytearray()
            for s in range(duration_sec):
                active = 4 <= s < 8
                for i in range(sample_rate):
                    if active:
                        val = int(9000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
                    else:
                        val = 0
                    buf.extend(struct.pack("<h", val))
            wf.writeframes(bytes(buf))

        # 3. Ghép thành raw MP4 rồi chuẩn hóa qua đúng lệnh CFR `-g 30 -sc_threshold 0 -movflags +faststart`
        raw_mp4 = tmp_dir / "raw.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-framerate",
                "1",
                "-i",
                str(tmp_dir / "f_%04d.jpg"),
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(raw_mp4),
            ],
            check=True,
            capture_output=True,
        )
        cmd = build_ffmpeg_playback_cmd(raw_mp4, out_mp4, has_audio=True, ffmpeg_bin=ffmpeg_bin)
        subprocess.run(cmd, check=True, capture_output=True)
    return out_mp4
