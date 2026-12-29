"""Công cụ quản lý và đồng bộ Video từ Google Drive ra bộ đệm ngoài dự án (`scripts/sync_drive_media.py`).

Ví dụ sử dụng trên Windows PowerShell:
  # 1. Xem trạng thái liên kết Google Drive và bộ đệm ngoài dự án
  .\\.venv\\Scripts\\python.exe scripts\\sync_drive_media.py --status

  # 2. Tải sẵn toàn bộ 12 video + ảnh thu nhỏ từ Google Drive về bộ đệm ngoài dự án (%LOCALAPPDATA%)
  .\\.venv\\Scripts\\python.exe scripts\\sync_drive_media.py --prefetch

  # 3. Đổi sang một link thư mục Google Drive mới hoặc đăng ký thêm video V01..V30 trên Drive
  .\\.venv\\Scripts\\python.exe scripts\\sync_drive_media.py --set-folder "https://drive.google.com/drive/folders/<ID>"
  .\\.venv\\Scripts\\python.exe scripts\\sync_drive_media.py --register V01 "https://drive.google.com/file/d/<FILE_ID>/view"

  # 4. Dọn bộ đệm ngoài dự án khi muốn giải phóng ổ C:
  .\\.venv\\Scripts\\python.exe scripts\\sync_drive_media.py --clear-cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sir.drive_media import (
    DriveFileSpec,
    DriveMediaManifest,
    default_drive_manifest_path,
    ensure_thumbs_archive_cached,
    extract_drive_id,
    get_drive_cache_status,
    get_external_media_cache_dir,
    resolve_or_fetch_video,
)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Đồng bộ video từ Google Drive về bộ đệm ngoài dự án")
    parser.add_argument("--status", action="store_true", help="Xem trạng thái link Drive và bộ đệm ngoài dự án")
    parser.add_argument("--prefetch", action="store_true", help="Tải trước toàn bộ video & thumbs từ Drive về bộ đệm")
    parser.add_argument("--only-vid", default="", help="Chỉ tải trước 1 mã video cụ thể (vd: EXT05)")
    parser.add_argument("--clear-cache", action="store_true", help="Xóa sạch bộ đệm ngoài dự án để giải phóng dung lượng")
    parser.add_argument("--set-folder", default="", help="Cập nhật link thư mục Google Drive chứa video")
    parser.add_argument(
        "--register",
        nargs=2,
        metavar=("VID", "DRIVE_LINK_OR_ID"),
        help="Đăng ký thêm một video (vd: V01 <link_file_drive>) vào configs/drive_media.json",
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    manifest_path = default_drive_manifest_path(project_root)
    manifest = DriveMediaManifest.load(manifest_path)

    if args.set_folder:
        fid = extract_drive_id(args.set_folder)
        manifest.folder_id = fid
        manifest.folder_url = f"https://drive.google.com/drive/folders/{fid}"
        manifest_path.write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[OK] Đã cập nhật link thư mục Google Drive: {manifest.folder_url}")

    if args.register:
        vid, link = args.register[0].strip(), args.register[1].strip()
        file_id = extract_drive_id(link)
        manifest.videos[vid] = DriveFileSpec(filename=f"{vid}.mp4", file_id=file_id)
        manifest_path.write_text(
            json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[OK] Đã gắn {vid} -> Google Drive File ID: {file_id}")

    if args.clear_cache:
        cache_dir = get_external_media_cache_dir()
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir)
            print(f"[OK] Đã dọn sạch bộ đệm ngoài dự án tại: {cache_dir}")
        else:
            print(f"[OK] Bộ đệm ngoài dự án đang trống: {cache_dir}")

    if args.prefetch or args.only_vid:
        if not args.only_vid and manifest.thumbs_archive:
            print("[Drive] Đang kiểm tra / tải gói ảnh thu nhỏ ra bộ đệm ngoài dự án...", flush=True)
            t_dir = ensure_thumbs_archive_cached(project_root)
            print(f"  -> [OK] Thư mục ảnh thu nhỏ đệm: {t_dir}", flush=True)

        targets = [args.only_vid.strip()] if args.only_vid.strip() else sorted(manifest.videos.keys())
        for vid in targets:
            print(f"[Drive] Đang đồng bộ {vid}.mp4 ...", flush=True)
            p = resolve_or_fetch_video(vid, project_root=project_root)
            if p is None:
                raise SystemExit(f"[LỖI] Không tìm thấy cấu hình Drive cho mã video '{vid}'")
            print(f"  -> [OK] {vid}: {p} ({p.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)

    status = get_drive_cache_status(project_root)
    if args.status or not any([args.prefetch, args.only_vid, args.clear_cache, args.set_folder, args.register]):
        print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
