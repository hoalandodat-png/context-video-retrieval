# Hướng dẫn cài đặt và chạy dự án

Các lệnh dưới đây chạy trên **Windows PowerShell** từ thư mục gốc của dự án.

```powershell
cd "F:\ĐỒ ÁN TỐT NGHIỆP"
```

## 1. Chạy giao diện web trên các kho công khai (`bilingual-so400m-vlm`, `bilingual-vi-en`, `heldout-30`, `ext-vn-24`)

Kho mã có sẵn 6 chỉ mục: `index/bilingual-so400m-vlm` (mặc định, 30 video: 24 tiếng Việt + 6 tiếng Anh, mã hóa ảnh `SigLIP2-SO400M-384` kèm 166 mô tả cảnh `Qwen2.5-VL-7B`), `index/bilingual-vi-en` (tầng nhẹ `Base-224` 30 video), `index/heldout-30` (30 video kiểm định độc lập `HO01–HO30`, trùng lặp `0/30`), `index/ext-vn-24`, `index/ext-vn-12` và `index/public-vn-v1`. Tìm kiếm và chấm điểm chỉ cần chỉ mục và trọng số mô hình. Để phát video và hiện ảnh thu nhỏ, ứng dụng tìm trong bộ đệm ngoài dự án. Xem [nguồn kho song ngữ 30 video](Nguon-video-Bilingual-VI-EN.md), [báo cáo nâng tầng SO400M + VLM](Bao-cao-Nang-tang-SO400M-VLM.md), [báo cáo kiểm định Heldout-30](Bao-cao-Thu-nghiem-Heldout-30.md) và [nguồn 24 video tiếng Việt](Nguon-video-Ext-VN-24.md).

[SIR-DATN-Videos](https://drive.google.com/drive/folders/1iaUU8p5K_AsWWyT2FxmzZxfQAJcNhiQc) chứa đủ 30 tệp video (`EXT01.mp4`–`EXT24.mp4`, `EN01.mp4`–`EN06.mp4`) và gói `ext_vn24_thumbs.zip` với 2.971 ảnh 1 fps. [Cấu hình Drive](../configs/drive_media.json) lưu mã tệp, kích thước và SHA-256. Bộ đệm mặc định nằm ở `%LOCALAPPDATA%\ContextVideoRetrieval\media_cache`. Có thể đổi vị trí bằng biến môi trường `SIR_MEDIA_CACHE_DIR`.

Lệnh `--status` đọc cấu hình và đếm tệp trên máy. Lệnh `--prefetch` cần quyền đọc để tải tệp còn thiếu và không dùng phiên đăng nhập Chrome. Nếu chỉ có quyền qua trình duyệt, mở thư mục bằng tài khoản được cấp quyền, đặt 30 tệp MP4 vào `playback\` và tệp ZIP vào `archives\` trong bộ đệm. Khi chạy `--prefetch`, ứng dụng kiểm tra SHA-256 của ZIP, giải nén vào `thumbs\` rồi xóa bản ZIP trong `archives\`.

```powershell
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --prefetch
```

Nếu không có quyền truy cập Drive hoặc thiếu tệp, có thể dựng bộ đệm trực tiếp từ Wikimedia Commons với FFmpeg và FFprobe. Lệnh này giữ MP4 hiện có và tạo lại ảnh của cả 24 video. Script cập nhật CSV theo tệp trên máy, nên kiểm tra khác biệt nếu dùng bản FFmpeg khác.

```powershell
.\.venv\Scripts\python.exe scripts\build_public_vn_corpus.py --subset 24 --extract-thumbs
.\.venv\Scripts\python.exe -m sir.check --index index/ext-vn-24
```

### Tải trọng số khôi phục dấu cho truy vấn không dấu

Các cấu hình `C1`, `C2` và `D1` sử dụng mô hình cục bộ [Claví vi-VN](https://huggingface.co/ai4irl/clavi-accent-restoration) (~22 MB) khi người dùng nhập tiếng Việt không dấu. Trên máy mới cài, chạy lệnh đầu một lần khi có mạng; lệnh thứ hai kiểm tra `SHA-256` của ba tệp trọng số trên đĩa:

```powershell
.\.venv\Scripts\python.exe -m sir.diacritics --download
.\.venv\Scripts\python.exe -m sir.diacritics
```

Nếu chưa tải mô hình này, hệ thống vẫn tìm bằng câu gốc trên nhánh từ khóa `tokens_ascii` và trả trạng thái `diacritics_status="unavailable"`.

### Khởi động máy chủ web

```powershell
# Mở máy chủ trên kho song ngữ mặc định bilingual-so400m-vlm (30 video) tại http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000

# Hoặc dựng nhanh chỉ mục giả lập 60 giây trên CPU (không cần GPU hay mạng)
.\.venv\Scripts\python.exe scripts\run_demo.py
```

Giao diện tại `http://127.0.0.1:8000` có các nhóm chức năng chính:
1. Chọn chỉ mục và cấu hình (`A1..D1`): chuyển trực tiếp giữa `bilingual-so400m-vlm`, `bilingual-vi-en`, `heldout-30`, `ext-vn-24`, `ext-vn-12`, `public-vn-v1`, `demo-smoke` trên thanh trên cùng (tự giải phóng VRAM khi đổi bộ mã hóa ảnh).
2. Tham số: thay đổi trọng số kênh, giới hạn khoảng cách hai sự kiện, hoặc bật/tắt tự thêm dấu ngay trong phiên mà không ghi đè tệp YAML gốc.
3. So sánh 2 cấu hình: chạy song song 2 cấu hình (ví dụ `A1` và `D1`) trên cùng câu truy vấn để so khoảng thời gian hạng 1.
4. Chấm `A1–D1`: chạy đủ 10 cấu hình trên bộ nhãn của kho đang mở (`bilingual-so400m-vlm` và `bilingual-vi-en`: 24 câu song ngữ; `heldout-30`: 60 câu kiểm định độc lập; `ext-vn-24`: 72 câu hoặc riêng `PUB37–PUB72`), có tùy chọn chấm bản bỏ dấu.
5. Tìm ảnh / clip, Video ↔ Mô tả, Chạy ngẫu nhiên: tìm ngược từ ảnh ngoài hoặc clip ngắn (`POST /api/search/by-image`, `/api/search/by-clip`), xem mô tả cảnh `Qwen2.5-VL-7B` đã đánh sẵn hoặc tải tệp video cục bộ (`POST /api/describe/{vid}`, `/api/describe/upload`), tìm ngược từ đoạn mô tả tự do (`POST /api/search/by-description`), hoặc bật chế độ xáo trộn nhiều lượt video Việt–Anh (`POST /api/random-rounds`).
6. Xem dữ liệu kho và Lọc lượt 2: tra cứu danh sách cảnh `PySceneDetect`, lời thoại `PhoWhisper`/`Whisper`, chữ `VietOCR`, bảng điểm RRF và phản hồi liên quan lượt 2.

Nếu muốn tự chạy lại bước dựng chỉ mục `SigLIP2-SO400M-384 + Qwen2.5-VL-7B` (4-bit NF4 trên GPU 8 GB VRAM), cài thêm nhóm phụ thuộc tùy chọn `vlm`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml,vlm]"
.\.venv\Scripts\python.exe scripts\build_so400m_vlm_index.py
```

Để dừng máy chủ web đang chạy nền trước khi đo hiệu năng dòng lệnh:

```powershell
.\scripts\stop_web.ps1
```

## 2. Kiểm tra môi trường và chạy kiểm thử tự động

```powershell
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v
```

## 3. Quy trình gán nhãn, lập chỉ mục và đánh giá trên kho tự quay (`V01–V30`)

Kịch bản điều phối [`scripts/run_self_recorded_pipeline.py`](../scripts/run_self_recorded_pipeline.py) kiểm tra tự động tiến độ quay, thời lượng chuẩn `180s–300s`, tính chống rò rỉ `source_group`, độ đồng thuận gán lại mù 48 giờ (`mean tIoU >= 0,70`) và khóa chấm 1 lần trên tập `Test`:

```powershell
# 1. Chép V01..V30 vào data\raw\ rồi kiểm tra tiến độ và chuẩn hóa sang MP4 30 fps CFR
.\.venv\Scripts\python.exe scripts\run_self_recorded_pipeline.py --stage status
.\.venv\Scripts\python.exe scripts\run_self_recorded_pipeline.py --stage normalize-raw

# 2. Mở công cụ gán nhãn trên http://127.0.0.1:8010 (Dev 48 câu -> Test 72 câu -> sau 48h gán lại 20 câu)
.\.venv\Scripts\python.exe -m sir.labeler --port 8010

# 3. Dừng web chính để trống VRAM, lập chỉ mục và chấm tập Dev (chọn --encoder base hoặc so400m)
.\scripts\stop_web.ps1
.\.venv\Scripts\python.exe scripts\run_self_recorded_pipeline.py --stage ingest-dev --encoder base
.\.venv\Scripts\python.exe scripts\run_self_recorded_pipeline.py --stage eval-dev

# 4. Kiểm định nhãn & độ đồng thuận 48 giờ, rồi chạy chấm khóa ĐÚNG 1 LẦN trên tập Test
.\.venv\Scripts\python.exe scripts\run_self_recorded_pipeline.py --stage validate-labels
.\.venv\Scripts\python.exe scripts\run_self_recorded_pipeline.py --stage locked-test --encoder base
```

Kết quả chấm khóa 1 lần (gồm mã khóa phiên bản `version_locks.txt` và 3 tệp TSV tổng hợp trạng thái, độ trễ, chỉ số) được xuất vào `runs\test_final\`. Nếu muốn chạy thủ công từng bước thay cho kịch bản điều phối, dùng trực tiếp `python -m sir.ingest`, `python -m sir.check`, `scripts/validate_corpus_and_labels.py` và `scripts/run_experiments.py --mode locked-test`.
