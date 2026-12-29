"""Kiểm thử mô-đun liên kết & đệm video ngoài dự án từ Google Drive (`sir.drive_media`)."""

import hashlib
import json
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import pytest

from sir import drive_media
from sir.api import create_app
from sir.encoders import DeterministicBagEncoder
from sir.storage import FrameRecord, VideoRecord, build_index_atomic


def test_extract_drive_id_variants() -> None:
    assert (
        drive_media.extract_drive_id("https://drive.google.com/drive/folders/1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1?usp=sharing")
        == "1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1"
    )
    assert (
        drive_media.extract_drive_id("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOpQrStUvWxYz012345/view")
        == "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    )
    assert (
        drive_media.extract_drive_id("https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOpQrStUvWxYz012345")
        == "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    )
    assert drive_media.extract_drive_id("1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1") == "1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1"


def test_external_drive_cache_streams_206_when_project_has_zero_local_videos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    external_cache = tmp_path / "external_appdata_cache"
    monkeypatch.setenv("SIR_MEDIA_CACHE_DIR", str(external_cache))

    fake_mp4 = b"FAKE_MP4_STREAM_" + bytes(range(256)) * 8
    mp4_sha = hashlib.sha256(fake_mp4).hexdigest()

    thumbs_zip_bytes_path = tmp_path / "remote_thumbs.zip"
    with zipfile.ZipFile(thumbs_zip_bytes_path, "w") as zf:
        zf.writestr("EXT01_0000.jpg", b"\xff\xd8\xff\xe0FAKE_JPEG_DATA")
    zip_bytes = thumbs_zip_bytes_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()

    remote_blobs = {
        "FILE_ID_EXT01_MP4": fake_mp4,
        "FILE_ID_THUMBS_ZIP": zip_bytes,
    }

    def _fake_https_download(file_id: str, part_path: Path, timeout: int = 180) -> bool:
        blob = remote_blobs.get(file_id)
        if blob is None:
            return False
        part_path.write_bytes(blob)
        return True

    monkeypatch.setattr(drive_media, "_download_via_https", _fake_https_download)

    (project_root / "configs").mkdir(parents=True)
    for cfg_src in Path(__file__).resolve().parent.parent.joinpath("configs").glob("*.yaml"):
        (project_root / "configs" / cfg_src.name).write_bytes(cfg_src.read_bytes())

    (project_root / "configs" / "drive_media.json").write_text(
        json.dumps(
            {
                "provider": "google_drive",
                "folder_name": "SIR-DATN-Videos",
                "folder_id": "1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1",
                "folder_url": "https://drive.google.com/drive/folders/1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1",
                "thumbs_archive": {
                    "filename": "ext_vn12_thumbs.zip",
                    "file_id": "FILE_ID_THUMBS_ZIP",
                    "sha256": zip_sha,
                    "size_bytes": len(zip_bytes),
                },
                "videos": {
                    "EXT01": {
                        "filename": "EXT01.mp4",
                        "file_id": "FILE_ID_EXT01_MP4",
                        "sha256": mp4_sha,
                        "size_bytes": len(fake_mp4),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    enc = DeterministicBagEncoder(dim=32)
    idx_dir = build_index_atomic(
        project_root / "index" / "ext-vn-12",
        version="ext-vn-12",
        split="ext",
        encoder_id=enc.encoder_id,
        videos=[VideoRecord("EXT01", "playback/EXT01.mp4", 10_000, "SG1", "ext", "CC BY", mp4_sha)],
        frames=[FrameRecord("EXT01", s * 1000, f"EXT01_{s:04d}.jpg") for s in range(10)],
        frame_vectors=enc.encode_texts(["cảnh thử nghiệm" for _ in range(10)]),
        evidences=[],
    )

    # Thư mục project_root/data hoàn toàn KHÔNG chứa bất kỳ tệp MP4 hay JPG nào!
    app = create_app(
        index_dir=idx_dir,
        data_root=project_root / "data" / "public_vn",
        project_root=project_root,
        image_encoder=enc,
        text_encoder=enc,
    )
    client = TestClient(app)

    r_thumb = client.get("/thumb/ext-vn-12/EXT01_0000.jpg")
    assert r_thumb.status_code == 200
    assert r_thumb.content.startswith(b"\xff\xd8\xff\xe0FAKE_JPEG_DATA")

    r_206 = client.get("/media/EXT01", headers={"Range": "bytes=0-63"})
    assert r_206.status_code == 206
    assert len(r_206.content) == 64
    assert r_206.content == fake_mp4[:64]

    # Xác nhận tệp được lưu ở external_cache chứ KHÔNG nằm trong project_root!
    assert (external_cache / "playback" / "EXT01.mp4").is_file()
    assert not list(project_root.rglob("*.mp4"))
