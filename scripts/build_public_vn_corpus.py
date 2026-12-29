"""Tải bộ video tiếng Việt thực tế có giấy phép mở (CC0 / CC BY 3.0 / CC BY 4.0 / Public Domain)
từ Wikimedia Commons (`EXT01–EXT24`), chuẩn hóa MP4 phát lại CFR (`-g 30 +faststart`) vào bộ đệm
ngoài dự án (`SIR_MEDIA_CACHE_DIR` hoặc `%LOCALAPPDATA%\\SceneIntelligenceRetrieval\\media_cache`)
và xuất danh mục CSV:
- `data/public_vn.csv` (4 video `EXT01–EXT04` cho `index/public-vn-v1`),
- `data/ext_vn12.csv`  (12 video `EXT01–EXT12` cho `index/ext-vn-12`),
- `data/ext_vn24.csv`  (24 video `EXT01–EXT24` cho `index/ext-vn-24`).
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
from sir.ingest import extract_frames_1fps_with_pts, probe_media_info, resolve_ffmpeg_binary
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
    {
        "vid": "EXT13",
        "title": "Khoa học thiên văn: Ra xem nhật thực, cách xem không hư mắt",
        "url": "https://upload.wikimedia.org/wikipedia/commons/f/fc/Ra_Xem_Nh%E1%BA%ADt_th%E1%BB%B1c%2C_C%C3%A1ch_Xem_Kh%C3%B4ng_H%C6%B0_M%E1%BA%AFt.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_SCIENCE_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Ra Xem Nhat thuc, Cach Xem Khong Hu Mat.webm)",
    },
    {
        "vid": "EXT14",
        "title": "Quốc phòng - Hàng hải: Thượng cờ hai tàu ngầm hố đen đại dương của Việt Nam",
        "url": "https://upload.wikimedia.org/wikipedia/commons/4/4a/Th%C6%B0%E1%BB%A3ng_c%E1%BB%9D_hai_t%C3%A0u_ng%E1%BA%A7m_%27h%E1%BB%91_%C4%91en_%C4%91%E1%BA%A1i_d%C6%B0%C6%A1ng%27_c%E1%BB%A7a_Vi%E1%BB%87t_Nam.ogv",
        "ext": ".ogv",
        "source_group": "SG_EXT_MARITIME_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Thuong co hai tau ngam ho den dai duong cua Viet Nam.ogv)",
    },
    {
        "vid": "EXT15",
        "title": "Bảo tàng Di sản Người Việt gây quỹ mở rộng hoạt động (VOA)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/3/3c/Vietnamese_Heritage_Museum_raises_funds_to_expand_operations.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_MUSEUM_01",
        "rights": "Public Domain - Wikimedia Commons (File:Vietnamese Heritage Museum raises funds to expand operations.webm)",
    },
    {
        "vid": "EXT16",
        "title": "Kiến trúc văn hóa Huế: Làng An Bằng, Vinh An, Phú Vang, Thừa Thiên Huế",
        "url": "https://upload.wikimedia.org/wikipedia/commons/8/8d/Nh%E1%BB%AFng_ng%C3%B4i_m%E1%BB%99_ti%E1%BB%81n_t%E1%BB%B7_L%C3%80NG_AN_B%E1%BA%B0NG%2C_VINH_AN%2C_PH%C3%9A_VANG%2C_TH%E1%BB%AAA_THI%C3%8AN_HU%E1%BA%BE.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_HERITAGE_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Nhung ngoi mo tien ty LANG AN BANG...webm)",
    },
    {
        "vid": "EXT17",
        "title": "Di sản đô thị: Bưu điện Trung tâm Sài Gòn ngày 14.08.2016",
        "url": "https://upload.wikimedia.org/wikipedia/commons/2/2d/14.08.2016_B%C6%B0u_%C4%90i%E1%BB%87n_S%C3%A0i_G%C3%B2n%2C_S%C3%A0i_G%C3%B2n%2C_Vi%E1%BB%87t_Nam.ogv",
        "ext": ".ogv",
        "source_group": "SG_EXT_SAIGON_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:14.08.2016 Buu Dien Sai Gon, Sai Gon, Viet Nam.ogv)",
    },
    {
        "vid": "EXT18",
        "title": "Khám phá Bưu điện cổ Sài Gòn (Old Post Office in Sai Gon)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/c1/Old_Post_Office_in_Sai_Gon.ogv",
        "ext": ".ogv",
        "source_group": "SG_EXT_SAIGON_02",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:Old Post Office in Sai Gon.ogv)",
    },
    {
        "vid": "EXT19",
        "title": "Video quay dọc (9:16): Thăm Bưu điện Trung tâm Sài Gòn",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/c5/%28Saigon%29_Kho%E1%BA%A3nh_Kh%E1%BA%AFc_Saigon_L%E1%BA%A7n_%C4%90%E1%BA%A7u_Trong_Anh_-_Th%C4%83m_B%C6%B0u_%C4%90i%E1%BB%87n_Trung_T%C3%A2m.ogv",
        "ext": ".ogv",
        "source_group": "SG_EXT_PORTRAIT_01",
        "rights": "CC BY 3.0 - Wikimedia Commons (File:(Saigon) Khoanh Khac Saigon Lan Dau Trong Anh.ogv)",
    },
    {
        "vid": "EXT20",
        "title": "Không gian buôn bán tại Chợ Hội An (HoiAn Market)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/e/e1/HoiAn_Market.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_MARKET_01",
        "rights": "CC0 1.0 Public Domain - Wikimedia Commons (File:HoiAn Market.webm)",
    },
    {
        "vid": "EXT21",
        "title": "Video lễ hội quay dọc (9:16): Rước kiệu xoay ở Mễ Trì, Nam Từ Liêm, Hà Nội",
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/a3/Vietnamese_palanquin_turning_in_Me_Tri%2C_Nam_Tu_Liem%2C_Hanoi.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_FESTIVAL_01",
        "rights": "CC BY 4.0 - Wikimedia Commons (File:Vietnamese palanquin turning in Me Tri, Nam Tu Liem, Hanoi.webm)",
    },
    {
        "vid": "EXT22",
        "title": "Điện ảnh lịch sử: Mưa Đỏ - Niềm vui nho nhỏ của Tiểu đội 1 ở Mặt trận Thành Cổ",
        "url": "https://upload.wikimedia.org/wikipedia/commons/c/ce/M%C6%AFA_%C4%90%E1%BB%8E_NI%E1%BB%80M_VUI_NHO_NH%E1%BB%8E_C%E1%BB%A6A_TI%E1%BB%82U_%C4%90%E1%BB%98I_1_%E1%BB%9E_M%E1%BA%B6T_TR%E1%BA%ACN_TH%C3%80NH_C%E1%BB%94.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_CINEMA_02",
        "rights": "CC BY 4.0 - Wikimedia Commons (File:MUA DO NIEM VUI NHO NHO CUA TIEU DOI 1 O MAT TRAN THANH CO.webm)",
    },
    {
        "vid": "EXT23",
        "title": "Điện ảnh lịch sử: Mưa Đỏ Official Trailer - Khởi chiếu tại rạp 22.08.2025",
        "url": "https://upload.wikimedia.org/wikipedia/commons/e/ef/M%C6%AFA_%C4%90%E1%BB%8E_OFFICIAL_TRAILER_Kh%E1%BB%9Fi_chi%E1%BA%BFu_t%E1%BA%A1i_r%E1%BA%A1p_22.08.2025.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_CINEMA_03",
        "rights": "CC BY 4.0 - Galaxy Studio - Wikimedia Commons (File:MUA DO OFFICIAL TRAILER Khoi chieu tai rap 22.08.2025.webm)",
    },
    {
        "vid": "EXT24",
        "title": "Thời sự quốc tế: Cảnh sát và người biểu tình đụng độ ở thủ đô Washington (VOA)",
        "url": "https://upload.wikimedia.org/wikipedia/commons/5/51/C%E1%BA%A3nh_s%C3%A1t_v%C3%A0_ng%C6%B0%E1%BB%9Di_bi%E1%BB%83u_t%C3%ACnh_%C4%91%E1%BB%A5ng_%C4%91%E1%BB%99_%E1%BB%9F_th%E1%BB%A7_%C4%91%C3%B4_Washington._-VOAInaug.webm",
        "ext": ".webm",
        "source_group": "SG_EXT_WORLD_01",
        "rights": "Public Domain - Wikimedia Commons (File:Canh sat va nguoi bieu tinh dung do o thu do Washington - VOAInaug.webm)",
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


def download_and_transcode(
    project_root: Path,
    max_duration_sec: int = 180,
    subset: int = 24,
    media_root: Path | None = None,
    extract_thumbs: bool = False,
) -> Path:
    if subset not in (4, 12, 24) or max_duration_sec <= 0:
        raise ValueError("Cần chọn 4, 12 hoặc 24 video và thời lượng dương.")
    data_dir = media_root if media_root is not None else get_external_media_cache_dir()
    raw_dir = data_dir / "raw_downloads"
    play_dir = data_dir / "playback"
    raw_dir.mkdir(parents=True, exist_ok=True)
    play_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = resolve_ffmpeg_binary("ffmpeg")
    headers = {
        "User-Agent": "SIRAcademicThesisBot/1.0 (https://github.com/hoalandodat-png/scene-intelligence-retrieval) Python-urllib/3.12"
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
                partial = raw_file.with_suffix(raw_file.suffix + ".part")
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(item["url"], headers=headers)
                        with urllib.request.urlopen(req, timeout=240) as resp, partial.open("wb") as f_out:
                            expected_size = resp.headers.get("Content-Length")
                            while True:
                                chunk = resp.read(1024 * 512)
                                if not chunk:
                                    break
                                f_out.write(chunk)
                        if expected_size and partial.stat().st_size != int(expected_size):
                            raise OSError(f"Tệp tải chưa đủ dữ liệu cho {vid}")
                        partial.replace(raw_file)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            raise
                        wait_s = 3.0 * (attempt + 1)
                        print(f"  [Thử lại sau {wait_s:.0f}s] {vid}: {exc}", flush=True)
                        time.sleep(wait_s)
                time.sleep(1.0)
                print(f"  -> Đã lưu {raw_file.name} ({raw_file.stat().st_size / 1e6:.2f} MB)", flush=True)

            print(f"[Chuẩn hóa MP4 CFR -g 30 +faststart] {vid}.mp4...", flush=True)
            output = play_file.with_suffix(".part.mp4")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(raw_file),
                "-loglevel", "error",
                "-map", "0:v:0",
                "-map", "0:a:0?",
                "-t",
                str(max_duration_sec),
                "-vf",
                "scale='if(gt(iw,ih),min(1280,iw),-2)':'if(gt(iw,ih),-2,min(1280,ih))'",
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
                str(output),
            ]
            # Missing audio is allowed by the optional map. Never hide an encoder error by dropping audio.
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            probe_media_info(output)
            output.replace(play_file)

        info = probe_media_info(play_file)
        if extract_thumbs:
            extract_frames_1fps_with_pts(play_file, vid, data_dir / "thumbs")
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

    if len(manifest_rows) >= 12:
        manifest_12 = project_root / "data" / "ext_vn12.csv"
        _write_manifest(manifest_12, manifest_rows[:12])
        print(f"[OK] Đã ghi danh mục 12 video tại: {manifest_12}", flush=True)

    if len(manifest_rows) >= 24:
        manifest_24 = project_root / "data" / "ext_vn24.csv"
        _write_manifest(manifest_24, manifest_rows[:24])
        print(f"[OK] Đã ghi danh mục 24 video tại: {manifest_24}", flush=True)
        return manifest_24

    return project_root / "data" / ("ext_vn12.csv" if len(manifest_rows) > 4 else "public_vn.csv")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Tải & chuẩn hóa bộ 24 video tiếng Việt giấy phép mở (Ext-VN-24)")
    parser.add_argument("--max-duration-sec", type=int, default=180)
    parser.add_argument("--subset", type=int, default=24, choices=[4, 12, 24])
    parser.add_argument("--extract-thumbs", action="store_true", help="Tạo ảnh 1 fps cho giao diện web")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    download_and_transcode(root, max_duration_sec=args.max_duration_sec, subset=args.subset,
                           extract_thumbs=args.extract_thumbs)


if __name__ == "__main__":
    main()
