# Hướng dẫn cài đặt và chạy dự án

Các lệnh dưới đây chạy trên **Windows PowerShell** từ thư mục gốc của dự án.

```powershell
cd "F:\ĐỒ ÁN TỐT NGHIỆP"
```

## 1. Chạy giao diện web trên kho song ngữ 30 video (`bilingual-vi-en`) và `ext-vn-24`

Kho mã có sẵn chỉ mục `index/bilingual-vi-en` (30 video: 24 tiếng Việt + 6 tiếng Anh), `index/ext-vn-24`, `index/ext-vn-12` và `index/public-vn-v1`. Tìm kiếm và chấm điểm chỉ cần chỉ mục và trọng số mô hình. Để phát video và hiện ảnh thu nhỏ, ứng dụng tìm trong bộ đệm ngoài dự án. Xem [nguồn kho song ngữ 30 video](Nguon-video-Bilingual-VI-EN.md) và [nguồn 24 video tiếng Việt](Nguon-video-Ext-VN-24.md).

[SIR-DATN-Videos](https://drive.google.com/drive/folders/1iaUU8p5K_AsWWyT2FxmzZxfQAJcNhiQc) chứa đủ 30 tệp video (`EXT01.mp4`–`EXT24.mp4`, `EN01.mp4`–`EN06.mp4`) và gói `ext_vn24_thumbs.zip` với 2.971 ảnh 1 fps. [Cấu hình Drive](../configs/drive_media.json) lưu mã tệp, kích thước và SHA-256. Bộ đệm mặc định nằm ở `%LOCALAPPDATA%\SceneIntelligenceRetrieval\media_cache`. Có thể đổi vị trí bằng biến môi trường `SIR_MEDIA_CACHE_DIR`.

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
# Mở máy chủ trên kho song ngữ bilingual-vi-en (30 video) tại http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000

# Hoặc dựng nhanh chỉ mục giả lập 60 giây trên CPU (không cần GPU hay mạng)
.\.venv\Scripts\python.exe scripts\run_demo.py
```

Giao diện tại `http://127.0.0.1:8000` gồm các phần:
1. **Chọn chỉ mục và cấu hình (`A1..D1`):** Chuyển trực tiếp giữa `bilingual-vi-en`, `ext-vn-24`, `ext-vn-12`, `public-vn-v1`, `demo-smoke`, `dev-v1` trên thanh trên cùng.
2. **Tham số:** Thử thay đổi trọng số kênh, giới hạn khoảng cách hai sự kiện, hoặc bật/tắt tự thêm dấu ngay trong phiên mà không ghi đè tệp YAML gốc.
3. **So sánh 2 cấu hình:** Chạy song song 2 cấu hình (ví dụ `A1` và `D1`) trên cùng câu truy vấn để so khoảng thời gian hạng 1.
4. **Chấm A1–D1:** Chạy đủ 10 cấu hình trên bộ nhãn của kho đang mở (`bilingual-vi-en`: 24 câu song ngữ; `ext-vn-24`: 72 câu hoặc riêng PUB37–PUB72), có tùy chọn chấm bản bỏ dấu.
5. **Tìm ảnh / clip, Video ↔ Mô tả, Chạy ngẫu nhiên:** Tìm ngược từ ảnh ngoài/clip ngắn (`POST /api/search/by-image`, `/api/search/by-clip`), chuyển đổi hai chiều **Video → Mô tả** (chọn video trong kho qua `POST /api/describe/{vid}` hoặc tải tệp video cục bộ qua `POST /api/describe/upload`) và **Mô tả → Video** (`POST /api/search/by-description`), hoặc bật **Chạy ngẫu nhiên** (`POST /api/random-rounds`) để xáo trộn nhiều lượt video Việt–Anh mới mỗi lần chạy và tự phát nối tiếp.
6. **Xem dữ liệu kho & Lọc lượt 2:** Tra cứu danh sách cảnh `PySceneDetect`, lời thoại `PhoWhisper`/`Whisper` và chữ `VietOCR` theo từng video, xem bảng đóng góp điểm RRF và tinh chỉnh kết quả bằng phản hồi liên quan lượt 2.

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

### Bước 1: Chuẩn bị tệp video thô
Chép các tệp `V01.mp4` .. `V30.mp4` theo danh mục [data/dev.csv](../data/dev.csv) và [data/test.csv](../data/test.csv) vào `data\raw\`. Hệ thống mặc định dùng `PhoWhisper-small` bản CTranslate2 FP16 (`mad1999/pho-whisper-small-ct2`) chạy qua `faster-whisper` nên không cần khai báo `HF_TOKEN`.

### Bước 2: Gán nhãn mốc thời gian trên trình duyệt
```powershell
.\.venv\Scripts\python.exe -m sir.labeler --port 8010
```
Mở `http://127.0.0.1:8010`, gán lần lượt `dev` (48 câu), `test` (72 câu) và sau tối thiểu 48 giờ mở chế độ `relabel_48h` (20 câu ẩn mốc cũ) để kiểm tra độ đồng thuận biên thời gian:

```powershell
.\.venv\Scripts\python.exe scripts\validate_corpus_and_labels.py `
  --dev-labels labels\dev.jsonl `
  --test-labels labels\test.jsonl `
  --relabel-48h labels\relabel_48h.jsonl
```

### Bước 3: Lập chỉ mục và kiểm tra toàn vẹn
```powershell
.\.venv\Scripts\python.exe -m sir.ingest `
  --manifest data\dev.csv `
  --raw-dir data\raw `
  --auto-asr `
  --auto-ocr `
  --hybrid-text-encoder dangvantuan/vietnamese-document-embedding `
  --out index\dev-v1

.\.venv\Scripts\python.exe -m sir.check --index index\dev-v1 --canary configs\canary_dev.json
```

### Bước 4: Đánh giá trên `Dev` và chấm khóa 1 lần trên `Test`
```powershell
# Chạy đối sánh A1..D1 và phân tích lỗi trên tập Dev
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode dev-ablation --index index\dev-v1 --labels labels\dev.jsonl
.\.venv\Scripts\python.exe scripts\run_robustness_and_error_report.py --index index\dev-v1 --labels labels\dev.jsonl

# Ghi nhận mã khóa phiên bản trước khi mở tập Test
.\.venv\Scripts\python.exe -m sir.diagnostics --locks

# Lập chỉ mục và chấm 1 lần trên tập Test
.\.venv\Scripts\python.exe -m sir.ingest --manifest data\test.csv --raw-dir data\raw --auto-asr --auto-ocr --hybrid-text-encoder dangvantuan/vietnamese-document-embedding --out index\test-v1
.\.venv\Scripts\python.exe scripts\run_experiments.py --mode locked-test --index index\test-v1 --labels labels\test.jsonl --out-dir runs\test_final
```
Ba tệp TSV tổng hợp trạng thái, độ trễ và chỉ số sẽ được xuất ra trong `runs\test_final\`.
