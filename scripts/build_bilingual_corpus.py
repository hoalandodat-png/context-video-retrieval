"""Tải và chuẩn hóa 6 video tiếng Anh giấy phép mở (EN01–EN06) từ Wikimedia Commons
và ghép cùng 24 video tiếng Việt (EXT01–EXT24) thành danh mục song ngữ `data/bilingual_vi_en.csv`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.drive_media import get_external_media_cache_dir
from sir.ingest import (
    extract_frames_1fps_with_pts,
    probe_media_info,
    resolve_ffmpeg_binary,
)
from sir.storage import sha256_file


PUBLIC_ENGLISH_VIDEOS: list[dict[str, str]] = [
    {
        "vid": "EN01",
        "title": "Travis Kalanick on getting more people into fewer cars (WEF)",
        "source_group": "SG_EN_MOBILITY",
        "rights": "CC BY 3.0 (World Economic Forum / Wikimedia Commons)",
        "ext": ".webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/1c/AMNC16_-_Travis_Kalanick_on_getting_more_people_into_fewer_cars.webm",
    },
    {
        "vid": "EN02",
        "title": "Dr. Urvashi Sahni on education and changing mindsets (WEF)",
        "source_group": "SG_EN_EDU",
        "rights": "CC BY 3.0 (World Economic Forum / Wikimedia Commons)",
        "ext": ".webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/b/b4/Change_Boys%27_Mindsets_When_They%27re_Young.webm",
    },
    {
        "vid": "EN03",
        "title": "Ngozi Okonjo-Iweala on globalization and trade (WEF)",
        "source_group": "SG_EN_ECON",
        "rights": "CC BY 3.0 (World Economic Forum / Wikimedia Commons)",
        "ext": ".webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/c1/%22We_don%27t_want_to_repeat_the_same_story%22_Ngozi_Okonjo-Iweala_on_globalization.webm",
    },
    {
        "vid": "EN04",
        "title": "Francis Kéré on community architecture and building schools (WEF)",
        "source_group": "SG_EN_ARCH",
        "rights": "CC BY 3.0 (World Economic Forum / Wikimedia Commons)",
        "ext": ".webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/0d/%22We_should_do_it_ourselves%22_Francis_K%C3%A9r%C3%A9.webm",
    },
    {
        "vid": "EN05",
        "title": "Ursula von der Leyen on global cooperation and trust (WEF)",
        "source_group": "SG_EN_POLICY",
        "rights": "CC BY 3.0 (World Economic Forum / Wikimedia Commons)",
        "ext": ".webm",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/40/%27This_is_not_a_time_for_conflicts_or_polarization%27-_Ursula_von_der_Leyen.webm",
    },
    {
        "vid": "EN06",
        "title": "We Are DHS (2016) - public safety, aviation and emergency response",
        "source_group": "SG_EN_PUBLIC",
        "rights": "Public Domain (U.S. DHS / Wikimedia Commons)",
        "ext": ".ogv",
        "url": "https://upload.wikimedia.org/wikipedia/commons/5/5f/%22We_Are_DHS%22_%282016%29.ogv",
    },
]


def prepare_english_videos(
    project_root: Path,
    *,
    max_duration_sec: int = 120,
    extract_thumbs: bool = True,
) -> Path:
    cache_dir = get_external_media_cache_dir()
    raw_dir = cache_dir / "raw_downloads"
    play_dir = cache_dir / "playback"
    thumbs_dir = cache_dir / "thumbs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    play_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = resolve_ffmpeg_binary("ffmpeg")
    headers = {
        "User-Agent": "SIRAcademicThesisBot/1.0 (https://github.com/hoalandodat-png/scene-intelligence-retrieval) Python-urllib/3.12"
    }

    en_rows: list[dict[str, str]] = []
    for item in PUBLIC_ENGLISH_VIDEOS:
        vid = item["vid"]
        raw_file = raw_dir / f"{vid}{item['ext']}"
        play_file = play_dir / f"{vid}.mp4"

        if not play_file.is_file() or play_file.stat().st_size < 10_000:
            if not raw_file.is_file() or raw_file.stat().st_size < 10_000:
                print(f"[Download] {vid}: {item['title']}...", flush=True)
                part = raw_file.with_suffix(raw_file.suffix + ".part")
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(item["url"], headers=headers)
                        with urllib.request.urlopen(req, timeout=240) as resp, part.open("wb") as f_out:
                            while True:
                                chunk = resp.read(524_288)
                                if not chunk:
                                    break
                                f_out.write(chunk)
                        part.replace(raw_file)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        wait_s = 3.0 * (attempt + 1)
                        print(f"  [Retry in {wait_s:.0f}s] {vid}: {exc}", flush=True)
                        time.sleep(wait_s)
                time.sleep(1.0)
                print(f"  -> {raw_file.name} ({raw_file.stat().st_size / 1e6:.2f} MB)", flush=True)

            print(f"[Transcode CFR 30fps +faststart] {vid}.mp4...", flush=True)
            out_part = play_file.with_suffix(".part.mp4")
            # Giữ tỉ lệ gốc, giới hạn cạnh lớn <= 1280px và chia hết cho 2
            scale_vf = "scale='if(gte(iw,ih),min(1280,iw),-2)':'if(gte(iw,ih),-2,min(1280,ih))'"
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(raw_file),
                "-t",
                str(max_duration_sec),
                "-vf",
                scale_vf,
                "-r",
                "30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "25",
                "-g",
                "30",
                "-sc_threshold",
                "0",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-ac",
                "1",
                "-b:a",
                "128k",
                str(out_part),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"FFmpeg lỗi cho {vid}: {res.stderr[-600:]}")
            out_part.replace(play_file)
            print(f"  -> {play_file.name} ({play_file.stat().st_size / 1e6:.2f} MB)", flush=True)

        info = probe_media_info(play_file)
        if not info.has_audio:
            raise RuntimeError(f"Video tiếng Anh {vid} không có luồng âm thanh")
        if extract_thumbs:
            extracted = extract_frames_1fps_with_pts(play_file, vid, thumbs_dir, fps=1.0)
            print(f"  -> {vid}: {len(extracted)} thumbs, {info.duration_ms / 1000:.1f}s ({info.width}x{info.height})", flush=True)

        en_rows.append(
            {
                "vid": vid,
                "rel_path": f"playback/{vid}.mp4",
                "duration_ms": str(info.duration_ms),
                "source_group": item["source_group"],
                "split": "ext",
                "rights": item["rights"],
                "sha256": sha256_file(play_file),
            }
        )

    # Ghép 24 video tiếng Việt từ data/ext_vn24.csv + 6 video tiếng Anh -> data/bilingual_vi_en.csv
    vn_csv = project_root / "data" / "ext_vn24.csv"
    with vn_csv.open("r", encoding="utf-8-sig", newline="") as f:
        vn_rows = list(csv.DictReader(f))

    out_csv = project_root / "data" / "bilingual_vi_en.csv"
    fieldnames = ["vid", "rel_path", "duration_ms", "source_group", "split", "rights", "sha256"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(vn_rows)
        writer.writerows(en_rows)

    print(f"[OK] Wrote {out_csv} ({len(vn_rows)} VI + {len(en_rows)} EN = {len(vn_rows) + len(en_rows)} videos)")
    return out_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải và chuẩn hóa 6 video tiếng Anh EN01–EN06 cho kho song ngữ")
    parser.add_argument("--max-sec", type=int, default=120)
    parser.add_argument("--skip-thumbs", action="store_true")
    args = parser.parse_args()
    prepare_english_videos(
        Path(__file__).resolve().parent.parent,
        max_duration_sec=args.max_sec,
        extract_thumbs=not args.skip_thumbs,
    )


if __name__ == "__main__":
    main()
