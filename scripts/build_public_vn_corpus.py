"""Tải bộ 12 video tiếng Việt thực tế có giấy phép mở (CC BY 3.0 / CC BY 4.0 / Public Domain)
từ Wikimedia Commons (`EXT01–EXT12` — bộ `Ext-VN-12`), chuẩn hóa MP4 phát lại CFR (`-g 30 +faststart`)
và xuất đồng thời:
- `data/public_vn.csv` (4 video gốc `EXT01–EXT04` phục vụ đối chiếu hồi quy `index/public-vn-v1`),
- `data/ext_vn12.csv`  (trọn bộ 12 video đa chủ đề `EXT01–EXT12` cho `index/ext-vn-12`).

Toàn bộ kho dữ liệu lưu tách biệt tại `data/public_vn/`, không ảnh hưởng tới 30 mã `V01–V30`
trong sổ `Theo-doi-Scene-Intelligence-Retrieval.xlsx`.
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

from sir.ingest import probe_media_info, resolve_ffmpeg_binary
from sir.storage import sha256_file


PUBLIC_VIETNAMESE_VIDEOS = [
    {
        "vid": "EXT01",
        "title": "Cấp đổi giấy phép lái xe qua bưu điện",
        "url": "https://upload.wikimedia.org/wikipedia/commons/7/71/C%E1%BA%A5p_%C4%91%E1%BB%95i_gi%E1%BA%A5y_ph%C3%A9p_LX_qua_b%C6%B0u_%C4%91i%E1%BB%87n.ogv",
        "ext": ".ogv",
        "source_group": "SG_PUB_VNPOST_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Cap doi giay phep LX qua buu dien.ogv)",
    },
    {
        "vid": "EXT02",
        "title": "Bưu điện tỉnh Thanh Hóa nhận hồ sơ và trả kết quả thủ tục hành chính",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/8b/B%C6%B0u_%C4%91i%E1%BB%87n_t%E1%BB%89nh_Thanh_Ho%C3%A1_%C4%91%E1%BA%A9y_m%E1%BA%A1nh_d%E1%BB%8Bch_v%E1%BB%A5_nh%E1%BA%ADn_h%E1%BB%93_s%C6%A1%2C_gi%E1%BA%A3i_quy%E1%BA%BFt_v%C3%A0_tr%E1%BA%A3_k%E1%BA%BFt_qu%E1%BA%A3_th%E1%BB%A7_t%E1%BB%A5c_h%C3%A0nh_ch%C3%ADnh.ogv",
        "ext": ".ogv",
        "source_group": "SG_PUB_THANHHOA_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Buu dien tinh Thanh Hoa...ogv)",
    },
    {
        "vid": "EXT03",
        "title": "Thông điệp cộng đồng tiếng Việt (AAPI PSA)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/c9/AAPI_Hate_Crime_PSA_-_Vietnamese.webm",
        "ext": ".webm",
        "source_group": "SG_PUB_PSA_01",
        "rights": "Public Domain - Wikimedia Commons (File:AAPI Hate Crime PSA - Vietnamese.webm)",
    },
    {
        "vid": "EXT04",
        "title": "Bản tin truyền hình tiếng Việt VOA (Tân Thủ tướng Malaysia)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/6/63/T%C3%A2n_Th%E1%BB%A7_t%C6%B0%E1%BB%9Bng_Malaysia_s%E1%BA%B5n_s%C3%A0ng_%C3%A2n_x%C3%A1_l%C3%A3nh_t%E1%BB%A5_%C4%91%E1%BB%91i_l%E1%BA%ADp_%28VOA%29.webm",
        "ext": ".webm",
        "source_group": "SG_PUB_VOA_01",
        "rights": "Public Domain - Wikimedia Commons (VOA Vietnamese News Report)",
    },
    {
        "vid": "EXT05",
        "title": "Hướng dẫn rửa tay phòng bệnh đúng cách (SFDPH tiếng Việt)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/5/56/20200303_-_SFGovTV_-_SFDPH_WASH_HANDS_VIETNAMESE.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_HEALTH_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:20200303 - SFGovTV - SFDPH WASH HANDS VIETNAMESE.webm)",
    },
    {
        "vid": "EXT06",
        "title": "Tọa đàm y khoa: Kiến thức phòng dịch cùng Bác sĩ Mai",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/13/20200311_-_SFGovTV_-_VIETNAMESE-_Quick_Facts_on_Coronavirus_with_DR._Mai.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_HEALTH_02",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:20200311 - SFGovTV - VIETNAMESE- Quick Facts on Coronavirus with DR. Mai.webm)",
    },
    {
        "vid": "EXT07",
        "title": "Phối hợp chi trả lương hưu và trợ cấp BHXH qua hệ thống bưu điện",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/f4/Ph%E1%BB%91i_h%E1%BB%A3p_chi_tr%E1%BA%A3_l%C6%B0%C6%A1ng_h%C6%B0u_v%C3%A0_tr%E1%BB%A3_c%E1%BA%A5p_BHXH_qua_h%E1%BB%87_th%E1%BB%91ng_b%C6%B0u_%C4%91i%E1%BB%87n.ogv",
        "ext": ".ogv",
        "source_group": "SG_EXT_WELFARE_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Phoi hop chi tra luong huu va tro cap BHXH qua he thong buu dien.ogv)",
    },
    {
        "vid": "EXT08",
        "title": "Giáo dục địa lý: Các vùng khí hậu ở Việt Nam (Terra X tiếng Việt)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/1/19/C%C3%A1c_v%C3%B9ng_kh%C3%AD_h%E1%BA%ADu_%E1%BB%9F_Vi%E1%BB%87t_Nam_%28TerraX_redub%29.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_EDU_01",
        "rights": "CC BY 4.0 - Wikimedia Commons (File:Cac vung khi hau o Viet Nam (TerraX redub).webm)",
    },
    {
        "vid": "EXT09",
        "title": "Tài liệu lịch sử: Cuộc sống thường ngày ở La Mã cổ đại (Terra X tiếng Việt)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/0/02/Cu%E1%BB%99c_s%E1%BB%91ng_th%C6%B0%E1%BB%9Dng_ng%C3%A0y_%E1%BB%9F_La_M%C3%A3_c%E1%BB%95_%C4%91%E1%BA%A1i_%E2%80%93_c%C3%A1ch_m%E1%BB%8Di_ng%C6%B0%E1%BB%9Di_s%E1%BB%91ng%2C_Terra_X_%28ti%E1%BA%BFng_Vi%E1%BB%87t_redub%29.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_EDU_02",
        "rights": "CC BY 4.0 - Wikimedia Commons (File:Cuoc song thuong ngay o La Ma co dai, Terra X (tieng Viet redub).webm)",
    },
    {
        "vid": "EXT10",
        "title": "Bản tin thiên tai: Hội An sơ tán khách du lịch vì bão Damrey (VOA)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/86/H%E1%BB%99i_An_s%C6%A1_t%C3%A1n_kh%C3%A1ch_du_l%E1%BB%8Bch_v%C3%AC_b%C3%A3o_Damrey.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_WEATHER_01",
        "rights": "Public Domain - Wikimedia Commons (File:Hoi An so tan khach du lich vi bao Damrey.webm)",
    },
    {
        "vid": "EXT11",
        "title": "Phóng sự đời sống: Người dân mua sắm nhu yếu phẩm tại siêu thị (VNC TV)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/3/35/20200402_-_VNC_TV_-_Ng%C6%B0%E1%BB%9Di_d%C3%A2n_mua_s%E1%BA%AFm_tr%C6%B0%E1%BB%9Bc_gi%E1%BB%9D_c%C3%A1ch_ly_to%C3%A0n_d%C3%A2n_v%C3%AC_d%E1%BB%8Bch_Covid_19.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_LIFE_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:20200402 - VNC TV - Nguoi dan mua sam...webm)",
    },
    {
        "vid": "EXT12",
        "title": "Hậu trường điện ảnh Việt Nam: Thái Hòa và Kaity Nguyễn trong phim Tử Chiến Trên Không",
        "url": "https://upload.wikimedia.org/wikipedia/commons/e/e3/TH%C3%81I_HO%C3%80_V%C3%80_KAITY_NGUY%E1%BB%84N_T%C3%81I_XU%E1%BA%A4T_TRONG_PHIM_T%E1%BB%AC_CHI%E1%BA%BEN_TR%C3%8AN_KH%C3%94NG_D%E1%BB%B0_KI%E1%BA%BEN_KH%E1%BB%9EI_CHI%E1%BA%BEU_9.2025.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_CINEMA_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:THAI HOA VA KAITY NGUYEN TAI XUAT TRONG PHIM TU CHIEN TREN KHONG.webm)",
    },
]


def _write_manifest(csv_path: Path, rows: list[dict[str, str]]) -> None:
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["vid", "rel_path", "duration_ms", "source_group", "split", "rights", "sha256"],
        )
        writer.writeheader()
        writer.writerows(rows)


def download_and_transcode(project_root: Path, max_duration_sec: int = 180, subset: int = 12) -> Path:
    data_dir = project_root / "data" / "public_vn"
    raw_dir = data_dir / "raw"
    play_dir = data_dir / "playback"
    raw_dir.mkdir(parents=True, exist_ok=True)
    play_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = resolve_ffmpeg_binary("ffmpeg")
    headers = {
        "User-Agent": "SIRAcademicThesisBot/1.0 (https://github.com/google-research; contact: research-thesis@edu.vn) Python-urllib/3.12"
    }
    manifest_rows: list[dict[str, str]] = []
    selected = PUBLIC_VIETNAMESE_VIDEOS[:subset]

    for item in selected:
        vid = item["vid"]
        raw_file = raw_dir / f"{vid}{item['ext']}"
        play_file = play_dir / f"{vid}.mp4"

        if not play_file.is_file() or play_file.stat().st_size < 10_000:
            if not raw_file.is_file() or raw_file.stat().st_size < 10_000:
                print(f"[Tải xuống] {vid} — {item['title']}...", flush=True)
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(item["url"], headers=headers)
                        with urllib.request.urlopen(req, timeout=180) as resp, raw_file.open("wb") as f_out:
                            while True:
                                chunk = resp.read(1024 * 512)
                                if not chunk:
                                    break
                                f_out.write(chunk)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        wait_s = 3.0 * (attempt + 1)
                        print(f"  [Thử lại sau {wait_s:.0f}s] {vid}: {exc}", flush=True)
                        time.sleep(wait_s)
                time.sleep(1.2)
                print(f"  -> Đã lưu {raw_file.name} ({raw_file.stat().st_size / 1e6:.2f} MB)", flush=True)

            print(f"[Chuẩn hóa MP4 CFR -g 30 +faststart] {vid}.mp4...", flush=True)
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(raw_file),
                "-t",
                str(max_duration_sec),
                "-vf",
                "scale='min(1280,iw)':-2",
                "-r",
                "30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "fast",
                "-crf",
                "23",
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
                str(play_file),
            ]
            subprocess.run(cmd, check=True, capture_output=True)

        info = probe_media_info(play_file)
        sha = sha256_file(play_file)
        print(
            f"  -> [OK] {vid}.mp4: {info.duration_ms/1000:.1f}s | {info.width}x{info.height} | audio={info.has_audio}",
            flush=True,
        )
        manifest_rows.append(
            {
                "vid": vid,
                "rel_path": f"playback/{vid}.mp4",
                "duration_ms": str(info.duration_ms),
                "source_group": item["source_group"],
                "split": "ext",
                "rights": item["rights"],
                "sha256": sha,
            }
        )

    manifest_4 = project_root / "data" / "public_vn.csv"
    _write_manifest(manifest_4, manifest_rows[:4])
    print(f"[OK] Đã cập nhật danh mục 4 video đối chiếu tại: {manifest_4}", flush=True)

    if len(manifest_rows) > 4:
        manifest_12 = project_root / "data" / "ext_vn12.csv"
        _write_manifest(manifest_12, manifest_rows)
        print(f"[OK] Đã ghi danh mục {len(manifest_rows)} video Ext-VN-12 tại: {manifest_12}", flush=True)
        return manifest_12
    return manifest_4


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tải & chuẩn hóa bộ 12 video tiếng Việt thực tế giấy phép mở (Ext-VN-12)")
    parser.add_argument("--max-duration-sec", type=int, default=180)
    parser.add_argument("--subset", type=int, default=12, choices=[4, 12])
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    download_and_transcode(root, max_duration_sec=args.max_duration_sec, subset=args.subset)


if __name__ == "__main__":
    main()
