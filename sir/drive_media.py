"""Quản lý nạp và đệm Video / Ảnh thu nhỏ từ Google Drive ra bộ đệm ngoài dự án (`sir.drive_media`).

Mục tiêu thiết kế:
- Tách tệp phương tiện (`.mp4`, `.zip` ảnh thu nhỏ) ra một thư mục Google Drive riêng
  khai báo tại `configs/drive_media.json` để giữ thư mục mã nguồn gọn.
- Mỗi khi chạy dự án (`uvicorn sir.api:app`, `sir.labeler`, `scripts/sync_drive_media.py`), hệ thống tự động
  kiểm tra bộ đệm bên ngoài dự án (`%LOCALAPPDATA%\\ContextVideoRetrieval\\media_cache` hoặc biến môi trường
  `SIR_MEDIA_CACHE_DIR`), tự tải theo yêu cầu (on-demand) từ Google Drive, kiểm chứng mã băm `SHA-256`
  và ghi nguyên tử (`.part` -> `.mp4`) trước khi phát luồng `HTTP 206 Partial Content`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import html
import http.cookiejar
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import urllib.parse
import urllib.request
import zipfile

from sir import __version__

_LOG = logging.getLogger(__name__)
_GLOBAL_LOCK = threading.Lock()
_KEY_LOCKS: dict[str, threading.Lock] = {}

_DRIVE_FOLDER_RE = re.compile(r"/folders/([A-Za-z0-9_-]{10,})")
_DRIVE_FILE_RE = re.compile(r"(?:/d/|id=)([A-Za-z0-9_-]{10,})")
_FORM_ACTION_RE = re.compile(r'<form[^>]+id="download-form"[^>]+action="([^"]+)"', re.IGNORECASE)
_HIDDEN_INPUT_RE = re.compile(
    r'<input[^>]+type="hidden"[^>]+name="([^"]+)"[^>]+value="([^"]*)"',
    re.IGNORECASE,
)


class DriveMediaError(RuntimeError):
    """Lỗi khi không thể tải hoặc xác thực tệp phương tiện từ Google Drive."""


def _lock_for(key: str) -> threading.Lock:
    with _GLOBAL_LOCK:
        lk = _KEY_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _KEY_LOCKS[key] = lk
        return lk


def extract_drive_id(url_or_id: str) -> str:
    """Trích `file_id` hoặc `folder_id` từ đường dẫn Google Drive hoặc chuỗi ID trần."""
    raw = url_or_id.strip()
    m_folder = _DRIVE_FOLDER_RE.search(raw)
    if m_folder:
        return m_folder.group(1)
    m_file = _DRIVE_FILE_RE.search(raw)
    if m_file:
        return m_file.group(1)
    if re.fullmatch(r"[A-Za-z0-9_-]{10,}", raw):
        return raw
    raise ValueError(f"Không nhận diện được Google Drive ID từ: {url_or_id!r}")


def get_external_media_cache_dir() -> Path:
    """Trả về thư mục đệm video nằm NGOÀI thư mục dự án để dự án luôn gọn nhẹ."""
    override = os.environ.get("SIR_MEDIA_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        primary = (Path(local_app) / "ContextVideoRetrieval" / "media_cache").resolve()
        legacy = (Path(local_app) / "SceneIntelligenceRetrieval" / "media_cache").resolve()
        if not primary.exists() and legacy.exists():
            return legacy
        return primary
    primary = (Path.home() / ".cache" / "ContextVideoRetrieval" / "media_cache").resolve()
    legacy = (Path.home() / ".cache" / "SceneIntelligenceRetrieval" / "media_cache").resolve()
    if not primary.exists() and legacy.exists():
        return legacy
    return primary


@dataclass(frozen=True)
class DriveFileSpec:
    filename: str
    file_id: str
    sha256: str = ""
    size_bytes: int = 0

    @property
    def web_url(self) -> str:
        return f"https://drive.google.com/file/d/{self.file_id}/view"


@dataclass
class DriveMediaManifest:
    folder_name: str = "SIR-DATN-Videos"
    folder_id: str = ""
    folder_url: str = ""
    thumbs_archive: DriveFileSpec | None = None
    videos: dict[str, DriveFileSpec] = field(default_factory=dict)

    @classmethod
    def load(cls, manifest_path: Path) -> "DriveMediaManifest":
        if not manifest_path.is_file():
            return cls()
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        t_raw = raw.get("thumbs_archive")
        thumbs = (
            DriveFileSpec(
                filename=str(t_raw.get("filename", "thumbs.zip")),
                file_id=str(t_raw.get("file_id", "")),
                sha256=str(t_raw.get("sha256", "")),
                size_bytes=int(t_raw.get("size_bytes", 0) or 0),
            )
            if isinstance(t_raw, dict) and t_raw.get("file_id")
            else None
        )
        vids: dict[str, DriveFileSpec] = {}
        for vid, info in (raw.get("videos") or {}).items():
            if isinstance(info, dict) and info.get("file_id"):
                vids[str(vid)] = DriveFileSpec(
                    filename=str(info.get("filename", f"{vid}.mp4")),
                    file_id=str(info["file_id"]),
                    sha256=str(info.get("sha256", "")),
                    size_bytes=int(info.get("size_bytes", 0) or 0),
                )
        folder_id = str(raw.get("folder_id", ""))
        folder_url = str(raw.get("folder_url", "")) or (
            f"https://drive.google.com/drive/folders/{folder_id}" if folder_id else ""
        )
        return cls(
            folder_name=str(raw.get("folder_name", "SIR-DATN-Videos")),
            folder_id=folder_id,
            folder_url=folder_url,
            thumbs_archive=thumbs,
            videos=vids,
        )

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "provider": "google_drive",
            "folder_name": self.folder_name,
            "folder_id": self.folder_id,
            "folder_url": self.folder_url
            or (f"https://drive.google.com/drive/folders/{self.folder_id}" if self.folder_id else ""),
            "cache_env_var": "SIR_MEDIA_CACHE_DIR",
            "thumbs_archive": (
                {
                    "filename": self.thumbs_archive.filename,
                    "file_id": self.thumbs_archive.file_id,
                    "sha256": self.thumbs_archive.sha256,
                    "size_bytes": self.thumbs_archive.size_bytes,
                }
                if self.thumbs_archive
                else None
            ),
            "videos": {
                vid: {
                    "filename": spec.filename,
                    "file_id": spec.file_id,
                    "sha256": spec.sha256,
                    "size_bytes": spec.size_bytes,
                }
                for vid, spec in sorted(self.videos.items())
            },
        }
        return out


def default_drive_manifest_path(project_root: Path) -> Path:
    return project_root / "configs" / "drive_media.json"


def _sha256_path(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _looks_like_html(head_bytes: bytes, content_type: str = "") -> bool:
    if "text/html" in content_type.lower():
        return True
    stripped = head_bytes.lstrip()[:32].lower()
    return stripped.startswith((b"<!doctype html", b"<html", b"<head", b"<script"))


def _download_via_https(file_id: str, part_path: Path, timeout: int = 180) -> bool:
    """Tải trực tiếp qua HTTPS Google Drive (hỗ trợ tự vượt trang xác nhận quét virus tệp lớn)."""
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    headers = {
        "User-Agent": f"Mozilla/5.0 (Windows NT 10.0; Win64; x64) ContextVideoRetrieval/{__version__}"
    }
    urls = [
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
        f"https://drive.google.com/uc?export=download&id={file_id}",
    ]

    for url in urls:
        try:
            req = urllib.request.Request(url, headers=headers)
            with opener.open(req, timeout=timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                first_chunk = resp.read(65536)
                if not first_chunk:
                    continue
                if _looks_like_html(first_chunk, ctype):
                    page = (first_chunk + resp.read(262144)).decode("utf-8", errors="ignore")
                    m_act = _FORM_ACTION_RE.search(page)
                    if not m_act:
                        continue
                    action_url = html.unescape(m_act.group(1))
                    params = {
                        html.unescape(k): html.unescape(v)
                        for k, v in _HIDDEN_INPUT_RE.findall(page)
                    }
                    confirm_url = action_url + ("&" if "?" in action_url else "?") + urllib.parse.urlencode(params)
                    req2 = urllib.request.Request(confirm_url, headers=headers)
                    with opener.open(req2, timeout=timeout) as resp2:
                        ctype2 = resp2.headers.get("Content-Type", "")
                        head2 = resp2.read(65536)
                        if not head2 or _looks_like_html(head2, ctype2):
                            continue
                        with part_path.open("wb") as f_out:
                            f_out.write(head2)
                            while True:
                                buf = resp2.read(524288)
                                if not buf:
                                    break
                                f_out.write(buf)
                        return True
                else:
                    with part_path.open("wb") as f_out:
                        f_out.write(first_chunk)
                        while True:
                            buf = resp.read(524288)
                            if not buf:
                                break
                            f_out.write(buf)
                    return True
        except Exception as exc:
            _LOG.debug("HTTPS Drive download thử URL %s thất bại: %s", url, exc)
    return False


def _download_via_gdrive_cli(file_id: str, part_path: Path) -> bool:
    """Nhánh dự phòng dùng CLI `gdrive readonly download` khi tệp trên Drive để riêng tư."""
    gdrive_bin = shutil.which("gdrive")
    if not gdrive_bin:
        return False
    try:
        res = subprocess.run(
            [gdrive_bin, "readonly", "download", file_id, "--out", str(part_path)],
            capture_output=True,
            text=True,
            timeout=240,
        )
        return res.returncode == 0 and part_path.is_file() and part_path.stat().st_size > 0
    except Exception as exc:
        _LOG.debug("gdrive CLI download thất bại cho %s: %s", file_id, exc)
        return False


def download_drive_file_atomic(
    spec: DriveFileSpec,
    dest_path: Path,
    *,
    folder_url: str = "",
) -> Path:
    """Tải nguyên tử một tệp từ Google Drive về `dest_path` và kiểm tra SHA-256."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        if not spec.sha256 or _sha256_path(dest_path) == spec.sha256:
            return dest_path

    part_path = dest_path.with_suffix(dest_path.suffix + f".{os.getpid()}.part")
    try:
        ok = _download_via_https(spec.file_id, part_path)
        if not ok:
            ok = _download_via_gdrive_cli(spec.file_id, part_path)
        if not ok or not part_path.is_file() or part_path.stat().st_size == 0:
            hint = folder_url or spec.web_url
            raise DriveMediaError(
                f"Không tải được '{spec.filename}' từ Google Drive ({hint}). "
                "Hãy bật chia sẻ 'Bất kỳ ai có đường liên kết đều có thể xem' (Anyone with the link) cho thư mục Drive."
            )
        if spec.sha256:
            actual = _sha256_path(part_path)
            if actual != spec.sha256:
                raise DriveMediaError(
                    f"Sai mã băm SHA-256 khi tải '{spec.filename}' từ Drive: nhận {actual[:12]}..., cần {spec.sha256[:12]}..."
                )
        os.replace(part_path, dest_path)
        return dest_path
    finally:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass


def resolve_or_fetch_video(
    vid: str,
    *,
    project_root: Path,
    local_candidates: list[Path] | None = None,
    cache_dir: Path | None = None,
) -> Path | None:
    """Ưu tiên tệp cục bộ (nếu có), sau đó kiểm tra bộ đệm ngoài dự án hoặc tự tải từ Google Drive."""
    for cand in local_candidates or []:
        if cand.is_file() and cand.stat().st_size > 0:
            return cand.resolve()

    ext_cache = cache_dir or get_external_media_cache_dir()
    manifest = DriveMediaManifest.load(default_drive_manifest_path(project_root))
    spec = manifest.videos.get(vid)

    cached_mp4 = ext_cache / "playback" / (spec.filename if spec else f"{vid}.mp4")
    if cached_mp4.is_file() and cached_mp4.stat().st_size > 0:
        if spec is None or not spec.sha256 or (
            spec.size_bytes and cached_mp4.stat().st_size == spec.size_bytes
        ):
            return cached_mp4
        if _sha256_path(cached_mp4) == spec.sha256:
            return cached_mp4

    if spec is None:
        return None

    with _lock_for(f"video:{vid}"):
        return download_drive_file_atomic(spec, cached_mp4, folder_url=manifest.folder_url)


def ensure_thumbs_archive_cached(
    project_root: Path,
    *,
    cache_dir: Path | None = None,
) -> Path | None:
    """Tải và giải nén một lần gói ảnh thu nhỏ `thumbs.zip` từ Google Drive ra bộ đệm ngoài dự án."""
    manifest = DriveMediaManifest.load(default_drive_manifest_path(project_root))
    arch = manifest.thumbs_archive
    if arch is None:
        return None

    ext_cache = cache_dir or get_external_media_cache_dir()
    thumbs_dir = ext_cache / "thumbs"
    marker_tag = (arch.sha256 or arch.file_id)[:16]
    marker = thumbs_dir / f".extracted_{marker_tag}.ok"
    if marker.is_file():
        return thumbs_dir

    with _lock_for("thumbs_archive"):
        if marker.is_file():
            return thumbs_dir
        zip_dest = ext_cache / "archives" / arch.filename
        download_drive_file_atomic(arch, zip_dest, folder_url=manifest.folder_url)
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_dest, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                safe_name = Path(member.filename).name
                if not safe_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                target = thumbs_dir / safe_name
                with zf.open(member, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        marker.write_text(arch.file_id, encoding="utf-8")
        try:
            zip_dest.unlink()
        except OSError:
            pass
        return thumbs_dir


def resolve_or_fetch_thumb(
    rel_path: str,
    *,
    project_root: Path,
    local_candidates: list[Path] | None = None,
    cache_dir: Path | None = None,
    allow_remote_fetch: bool = True,
) -> Path | None:
    """Tìm ảnh thu nhỏ trong dự án hoặc trong bộ đệm ngoài dự án (tự giải nén từ Drive nếu cần)."""
    for cand in local_candidates or []:
        if cand.is_file():
            return cand.resolve()

    ext_cache = cache_dir or get_external_media_cache_dir()
    safe_rel = Path(rel_path).name
    cached_jpg = ext_cache / "thumbs" / safe_rel
    if cached_jpg.is_file():
        return cached_jpg

    if allow_remote_fetch:
        manifest = DriveMediaManifest.load(default_drive_manifest_path(project_root))
        vid_prefix = Path(safe_rel).stem.rsplit("_", 1)[0]
        if manifest.thumbs_archive is not None and (
            not manifest.videos or vid_prefix in manifest.videos
        ):
            try:
                ensure_thumbs_archive_cached(project_root, cache_dir=ext_cache)
                if cached_jpg.is_file():
                    return cached_jpg
            except DriveMediaError as exc:
                _LOG.warning("Chưa tải được gói ảnh thu nhỏ từ Drive: %s", exc)
    return None


def get_drive_cache_status(project_root: Path, *, cache_dir: Path | None = None) -> dict[str, object]:
    """Báo cáo trạng thái liên kết Google Drive và số video đã có trong bộ đệm ngoài dự án."""
    ext_cache = cache_dir or get_external_media_cache_dir()
    manifest = DriveMediaManifest.load(default_drive_manifest_path(project_root))
    cached_vids = []
    cached_bytes = 0
    for vid, spec in sorted(manifest.videos.items()):
        p = ext_cache / "playback" / spec.filename
        if p.is_file() and p.stat().st_size > 0:
            cached_vids.append(vid)
            cached_bytes += p.stat().st_size

    thumbs_count = len(list((ext_cache / "thumbs").glob("*.jpg"))) if (ext_cache / "thumbs").is_dir() else 0
    return {
        "configured": bool(manifest.folder_id or manifest.videos),
        "folder_name": manifest.folder_name,
        "folder_id": manifest.folder_id,
        "folder_url": manifest.folder_url,
        "cache_dir": str(ext_cache),
        "total_drive_videos": len(manifest.videos),
        "cached_videos": cached_vids,
        "cached_video_count": len(cached_vids),
        "cached_video_mb": round(cached_bytes / (1024 * 1024), 2),
        "cached_thumbs_count": thumbs_count,
    }
