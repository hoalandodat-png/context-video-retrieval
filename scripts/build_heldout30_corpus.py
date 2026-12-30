"""Tải, chuẩn hóa 30 fps CFR và tách ảnh 1 fps cho tập kiểm định độc lập 30 video công khai `heldout-30` (HO01-HO30).

- 100% tách rời (0/30 trùng lặp) với `EXT01-EXT24` và `EN01-EN06`.
- Toàn bộ tệp phát lại MP4 và ảnh thu nhỏ được lưu ngoài Git trong `%LOCALAPPDATA%\\ContextVideoRetrieval\\media_cache`.
- Xuất kèm `data/heldout_30.csv` và bảng ghi công `docs/Nguon-video-Heldout-30.md`.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sir.drive_media import get_external_media_cache_dir
from sir.ingest import (
    build_ffmpeg_playback_cmd,
    extract_frames_1fps_with_pts,
    probe_media_info,
    resolve_ffmpeg_binary,
)
from sir.storage import sha256_file

UA = {"User-Agent": "ContextVideoRetrievalThesis/0.7 (academic; https://github.com/hoalandodat-png/context-video-retrieval)"}

HELDOUT_30_SPECS: list[tuple[str, str, str, str]] = [
    # (vid, lang_group, source_group, commons_file_title)
    ("HO01", "vi", "SG_HO_VI_01", "File:How to Make a Box Pinhole Projector (SVS14391DIYPinholeProjector Vietnamese).webm"),
    ("HO02", "vi", "SG_HO_VI_02", "File:Interventions for Vietnamese Nail Salon Workers.webm"),
    ("HO03", "vi", "SG_HO_VI_03", "File:Vietnam Aims to Improve Coffee Supplier Reputation.theora.ogv"),
    ("HO04", "vi", "SG_HO_VI_04", "File:TỬ CHIẾN TRÊN KHÔNG OFFICIAL TRAILER Dự kiến khởi chiếu 19.09.2025.webm"),
    ("HO05", "vi", "SG_HO_VI_05", "File:TỬ CHIẾN TRÊN KHÔNG VỤ CƯỚP MÁY BAY CHẤN ĐỘNG QUA LỜI KỂ CỦA NHÂN CHỨNG.webm"),
    ("HO06", "vi", "SG_HO_VI_06", "File:MƯA ĐỎ - TEASER TRAILER 2 DỰ KIẾN KHỞI CHIẾU 22.8.2025.webm"),
    ("HO07", "vi", "SG_HO_VI_07", "File:Vietnamese Wikipedia newcomer registration - homepage enabled and newcomer tasks disabled.webm"),
    ("HO08", "vi", "SG_HO_VI_08", "File:Bưu Điện (TX Gò Công).ogv"),
    ("HO09", "vi", "SG_HO_VI_09", "File:Nhật thực Thái Nguyên 21-6-2020.webm"),
    ("HO10", "vi", "SG_HO_VI_10", "File:Traditional Vinh Long music-Vinh Long-Vietnam-110927-13-45-20.webm"),
    ("HO11", "vi", "SG_HO_VI_11", "File:Performance with traditional drums and percussion of the Thai ethnic group 2 (Taken in Khe Ran Village, Con Cuong District, Nghe An Province, Vietnam).webm"),
    ("HO12", "vi", "SG_HO_VI_12", "File:Vietnam Rail Tunnel.ogv"),
    ("HO13", "vi", "SG_HO_VI_13", "File:Driving in Kim Boi and Luong Son Districts.ogv"),
    ("HO14", "vi", "SG_HO_VI_14", "File:Vietnam-HUE.webm"),
    ("HO15", "vi", "SG_HO_VI_15", "File:Descending into Hanoi 20220730 093843.webm"),
    ("HO16", "vi", "SG_HO_VI_16", "File:Saigon traffic-oVbn3HeLDA0.webm"),
    ("HO17", "vi", "SG_HO_VI_17", "File:Elŝipiĝo de pasaĝeroj de sur la ŝipo Vina Express 01 en Vũng Tàu 01.webm"),
    ("HO18", "vi", "SG_HO_VI_18", "File:Ceramika metiejo en Vjetnamio.webm"),
    ("HO19", "vi", "SG_HO_VI_19", "File:Budhisma sanktejo en kaverno (Vjetnamio).webm"),
    ("HO20", "vi", "SG_HO_VI_20", "File:Vietnamese Families Calling Remote Alaskan Islands Home - VOANews.webm"),
    ("HO21", "en", "SG_HO_EN_01", "File:Al Gore - The Cost of Carbon - Agenda In Focus.webm"),
    ("HO22", "en", "SG_HO_EN_02", "File:Boston Consulting Group Video- Mobility Revolution in the City of Boston.webm"),
    ("HO23", "en", "SG_HO_EN_03", "File:20200326 - World Economic Forum - This is what Coronavirus does to the human body.webm"),
    ("HO24", "en", "SG_HO_EN_04", "File:How do we change our attitude towards climate change- - Christiana Figueres.webm"),
    ("HO25", "en", "SG_HO_EN_05", "File:Malala- Feminism Is Not Complicated.webm"),
    ("HO26", "en", "SG_HO_EN_06", "File:The Global Risk Report 2017.webm"),
    ("HO27", "en", "SG_HO_EN_07", "File:Did you know that NASA technology is all around you- From the camera in your phone to lifesaving medical devices \u2014 and so much more \u2014 innovations developed for space often come back to improve life on Eart (What is a NASA Spinoff).webm"),
    ("HO28", "en", "SG_HO_EN_08", "File:How Big is Space - We Asked a NASA Expert.webm"),
    ("HO29", "en", "SG_HO_EN_09", "File:Kate Rubins- Science on the Space Station.webm"),
    ("HO30", "en", "SG_HO_EN_10", "File:NASA-led Study Explains How Black Holes Shine in Hard X-rays.ogv"),
]


def _assert_disjoint_from_existing() -> None:
    existing: set[str] = set()
    for p in (ROOT / "docs" / "Nguon-video-Ext-VN-24.md", ROOT / "docs" / "Nguon-video-Bilingual-VI-EN.md"):
        if p.is_file():
            for m in re.finditer(r"commons\.wikimedia\.org/wiki/(File:[^)\s]+)", p.read_text(encoding="utf-8")):
                existing.add(urllib.parse.unquote(m.group(1)).replace("_", " ").strip().lower())
    overlap = [
        (vid, t)
        for vid, _, _, t in HELDOUT_30_SPECS
        if t.replace("_", " ").strip().lower() in existing
    ]
    if overlap:
        raise RuntimeError(f"Phát hiện video trùng với tập cũ: {overlap}")


def _fetch_commons_metadata(titles: list[str]) -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    for i in range(0, len(titles), 15):
        batch = titles[i : i + 15]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "format": "json",
                "titles": "|".join(batch),
                "prop": "videoinfo",
                "viprop": "url|size|mime|dimensions|extmetadata",
            }
        )
        req = urllib.request.Request(f"https://commons.wikimedia.org/w/api.php?{params}", headers=UA)
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        for p in ((data.get("query") or {}).get("pages") or {}).values():
            title = str(p.get("title") or "")
            vis = p.get("videoinfo") or []
            if not title or not vis:
                continue
            vi = vis[0]
            extm = vi.get("extmetadata") or {}
            lic = re.sub(r"<[^>]+>", "", str((extm.get("LicenseShortName") or {}).get("value") or "Open license")).strip()
            artist = re.sub(r"<[^>]+>", "", str((extm.get("Artist") or {}).get("value") or "Wikimedia Commons")).strip()
            artist = " ".join(artist.split())[:80] or "Wikimedia Commons"
            meta[title] = {
                "url": str(vi.get("url") or ""),
                "desc_url": str(vi.get("descriptionurl") or ""),
                "license": lic,
                "artist": artist,
            }
    return meta


def _download_file(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size > 10_000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out_f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
            tmp.replace(dst)
            return
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"Tải thất bại sau 3 lần ({url}): {exc}") from exc
            time.sleep(2.0 * attempt)


def _transcode_capped_120s(src: Path, dst: Path, max_seconds: int = 120) -> None:
    if dst.is_file() and dst.stat().st_size > 10_000:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    base_cmd = build_ffmpeg_playback_cmd(src, dst)
    # Chèn `-t <max_seconds>` ngay trước đường dẫn đầu ra để cắt gọn tối đa 120 giây đầu
    cmd = [*base_cmd[:-1], "-t", str(max_seconds), base_cmd[-1]]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Dự phòng nếu video không có luồng tiếng hoặc luồng tiếng lỗi: chuyển không audio
        ffmpeg = resolve_ffmpeg_binary("ffmpeg")
        cmd_no_aud = [
            ffmpeg, "-y", "-i", str(src),
            "-vf", "fps=30,scale='min(1280,iw)':'min(1280,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-an",
            "-movflags", "+faststart", "-t", str(max_seconds), str(dst),
        ]
        proc2 = subprocess.run(cmd_no_aud, capture_output=True, text=True)
        if proc2.returncode != 0:
            raise RuntimeError(f"FFmpeg lỗi cho {src.name}: {proc2.stderr[-300:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải và chuẩn hóa bộ kiểm định độc lập heldout-30 (HO01-HO30)")
    parser.add_argument("--max-seconds", type=int, default=120)
    args = parser.parse_args()

    _assert_disjoint_from_existing()
    cache_dir = get_external_media_cache_dir()
    raw_dir = cache_dir / "raw_heldout"
    pb_dir = cache_dir / "playback"
    thumbs_dir = cache_dir / "thumbs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    pb_dir.mkdir(parents=True, exist_ok=True)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    titles = [t for _, _, _, t in HELDOUT_30_SPECS]
    meta = _fetch_commons_metadata(titles)
    missing_meta = [t for t in titles if t not in meta or not meta[t].get("url")]
    if missing_meta:
        raise RuntimeError(f"Không lấy được URL Commons cho {len(missing_meta)} tệp: {missing_meta}")

    csv_rows: list[dict[str, str]] = []
    doc_lines: list[str] = [
        "# Nguồn video kiểm định độc lập Heldout-30 (`HO01–HO30`)",
        "",
        "Tập `heldout-30` gồm 30 video công khai giấy phép mở (20 video bối cảnh/tiếng Việt `HO01–HO20` và 10 video khoa học, khí hậu, công nghệ tiếng Anh `HO21–HO30`) lấy từ Wikimedia Commons, tách rời hoàn toàn (`0/30` trùng lặp) khỏi `EXT01–EXT24` và `EN01–EN06`.",
        "",
        "Bản chuẩn hóa cục bộ lấy tối đa 120 giây đầu, chuyển sang H.264 CFR 30 fps (`+faststart`), cạnh dài tối đa 1.280 px, âm thanh AAC mono (nếu có) và trích ảnh JPEG 1 fps vào bộ đệm ngoài Git (`%LOCALAPPDATA%\\ContextVideoRetrieval\\media_cache`).",
        "",
        "| Mã | Ngôn ngữ | Video trên Wikimedia Commons | Tác giả / Nguồn | Thời lượng | Giấy phép |",
        "| :--- | :---: | :--- | :--- | ---: | :--- |",
    ]

    t_all = time.perf_counter()
    for idx, (vid, lang_grp, sg, title) in enumerate(HELDOUT_30_SPECS, start=1):
        m = meta[title]
        ext = Path(urllib.parse.urlparse(m["url"]).path).suffix or ".webm"
        raw_p = raw_dir / f"{vid}{ext}"
        pb_p = pb_dir / f"{vid}.mp4"
        t0 = time.perf_counter()
        _download_file(m["url"], raw_p)
        _transcode_capped_120s(raw_p, pb_p, max_seconds=args.max_seconds)
        existing_th = list(thumbs_dir.glob(f"{vid}_*.jpg"))
        if not existing_th:
            extract_frames_1fps_with_pts(pb_p, vid, thumbs_dir, fps=1.0)
        info = probe_media_info(pb_p)
        sha = sha256_file(pb_p)
        n_th = len(list(thumbs_dir.glob(f"{vid}_*.jpg")))
        print(
            f"[{idx:02d}/30] {vid} ({lang_grp}): {info.duration_ms/1000:.1f}s | audio={info.has_audio} | "
            f"thumbs={n_th} | {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        csv_rows.append(
            {
                "vid": vid,
                "rel_path": f"playback/{vid}.mp4",
                "duration_ms": str(info.duration_ms),
                "source_group": sg,
                "split": "ext",
                "rights": m["license"],
                "sha256": sha,
            }
        )
        short_lbl = title[5:].rsplit(".", 1)[0].replace("|", "-").replace("\u2014", "-").replace("\u2013", "-")
        artist_clean = m["artist"].replace("|", "-").replace("\u2014", "-").replace("\u2013", "-")
        doc_lines.append(
            f"| {vid} | {lang_grp.upper()} | [{short_lbl}]({m['desc_url']}) | {artist_clean} | {info.duration_ms/1000:.1f} s | {m['license']} |"
        )

    csv_path = ROOT / "data" / "heldout_30.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["vid", "rel_path", "duration_ms", "source_group", "split", "rights", "sha256"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    doc_path = ROOT / "docs" / "Nguon-video-Heldout-30.md"
    doc_path.write_text("\n".join(doc_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Đã chuẩn hóa đủ 30/30 video heldout-30 sau {time.perf_counter() - t_all:.1f}s -> {csv_path} & {doc_path}")


if __name__ == "__main__":
    main()
