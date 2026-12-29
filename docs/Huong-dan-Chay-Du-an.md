# Hướng dẫn cài đặt và chạy dự án

Các lệnh dưới đây chạy trên **Windows PowerShell** từ thư mục gốc của dự án.

```powershell
cd "F:\ĐỒ ÁN TỐT NGHIỆP"
```

## 1. Chạy giao diện web trên kho 12 video tiếng Việt (`ext-vn-12`)

Chỉ mục đa phương thức `index/ext-vn-12` và `index/public-vn-v1` đã được đóng gói sẵn trong kho mã nguồn. Các tệp video chuẩn hóa (`EXT01.mp4` – `EXT12.mp4`) và gói ảnh thu nhỏ (`ext_vn12_thumbs.zip`) được tách ra thư mục Google Drive riêng để giữ kho mã nhẹ:

- Thư mục Google Drive: `SIR-DATN-Videos` (`https://drive.google.com/drive/folders/1j7ku5fH1J1cJnb6OIJPmOcJm2jGR1mW1`)
- Tệp ánh xạ ID và mã băm `SHA-256`: [configs/drive_media.json](../configs/drive_media.json)
- Thư mục đệm cục bộ (nằm ngoài dự án): `%LOCALAPPDATA%\SceneIntelligenceRetrieval\media_cache` (có thể đổi qua biến môi trường `SIR_MEDIA_CACHE_DIR`)

Khi chạy sang máy khác chưa đăng nhập tài khoản Drive sở hữu thư mục trên, hãy mở quyền chia sẻ thư mục `SIR-DATN-Videos` ở chế độ *Anyone with the link: Viewer* để tiện ích tải qua HTTPS hoạt động không cần OAuth.

```powershell
# Kiểm tra trạng thái bộ đệm ngoài dự án
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# (Tùy chọn) Tải trước toàn bộ 12 video và ảnh thu nhỏ về máy để dùng khi không có mạng
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --prefetch

# Gắn thêm một video mới từ link Google Drive vào configs/drive_media.json
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --register V01 "https://drive.google.com/file/d/<FILE_ID>/view"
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
# Mở máy chủ trên kho ext-vn-12 tại http://127.0.0.1:8000
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000

# Hoặc dựng nhanh chỉ mục giả lập 60 giây trên CPU (không cần GPU hay mạng)
.\.venv\Scripts\python.exe scripts\run_demo.py
```

Giao diện tại `http://127.0.0.1:8000` gồm các phần:
1. **Chọn chỉ mục và cấu hình (`A1..D1`):** Chuyển trực tiếp giữa `ext-vn-12`, `public-vn-v1`, `demo-smoke`, `dev-v1` trên thanh trên cùng.
2. **Tham số:** Thử thay đổi trọng số kênh, giới hạn khoảng cách hai sự kiện, hoặc bật/tắt tự thêm dấu ngay trong phiên mà không ghi đè tệp YAML gốc.
3. **So sánh 2 cấu hình:** Chạy song song 2 cấu hình (ví dụ `A1` và `D1`) trên cùng câu truy vấn để so khoảng thời gian hạng 1.
4. **Chấm A1–D1:** Chạy đủ 10 cấu hình trên bộ nhãn của kho đang mở (có tùy chọn chấm bản bỏ dấu), lọc xem riêng các câu `D1` trượt và bấm phát trực tiếp đoạn dự đoán cạnh các khoảng nhãn gốc.
5. **Xem dữ liệu kho & Lọc lượt 2:** Tra cứu danh sách cảnh `PySceneDetect`, lời thoại `PhoWhisper` và chữ `VietOCR` theo từng video, xem bảng đóng góp điểm RRF và tinh chỉnh kết quả bằng phản hồi liên quan lượt 2.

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
