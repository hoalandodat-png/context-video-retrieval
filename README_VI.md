# Scene Intelligence Retrieval

Hệ thống truy xuất khoảnh khắc video tiếng Việt chạy cục bộ trên ba nguồn tín hiệu: khung hình, lời thoại và chữ xuất hiện trên hình. Tài liệu tiếng Anh: [README.md](README.md).

Người dùng nhập câu mô tả tự nhiên bằng tiếng Việt (có dấu hoặc không dấu, tả hành động trực quan, diễn đạt lại lời thoại, nêu mã hiệu/chữ trên màn hình, hoặc chuỗi sự kiện có thứ tự như `"A rồi B"`, `"Trước khi B, thì A"`). Hệ thống trả về danh sách đoạn `[start_ms, end_ms)` khớp ngữ cảnh hoặc chủ động từ chối (`no_match`) khi thứ tự sự kiện bị đảo ngược hay mã số trong câu không xuất hiện.

## Phạm vi và dữ liệu đánh giá hiện tại

- **Kho công khai `Ext-VN-12`:** 12 video tiếng Việt giấy phép mở (`CC BY 3.0`, `CC BY 4.0`, `Public Domain`) từ Wikimedia Commons, tổng thời lượng `1.287 giây` (~21,5 phút) thuộc 7 nhóm chủ đề, gồm cả khung hình `16:9` lẫn `4:3`, đi kèm 36 câu đánh giá ([`labels/ext_vn12_eval.jsonl`](labels/ext_vn12_eval.jsonl): 30 câu có đáp án và 6 câu bẫy đối kháng).
- **Tập giữ kín trong `Ext-VN-12`:** 10 cấu hình `A1..D1` được cố định từ giai đoạn khảo sát 4 video đầu (`EXT01–EXT04`, 12 câu) và chấm giữ nguyên không chỉnh tham số trên 8 video mới (`EXT05–EXT12`, 24 câu tại [`labels/ext_vn12_unseen_eval.jsonl`](labels/ext_vn12_unseen_eval.jsonl)).
- **Kho 30 video tự quay (`V01–V30`):** Danh mục `data/dev.csv`, `data/test.csv`, công cụ gán nhãn `python -m sir.labeler` và kịch bản kiểm định gán lại mù sau 48 giờ (`scripts/validate_corpus_and_labels.py`) đã sẵn sàng cho quy trình chấm `Dev`/`Test` độc lập; kết quả trên `Ext-VN-12` không thay thế cho tập `Test` tự quay.

![Giao diện tìm kiếm và bảng chấm đối sánh 10 cấu hình A1-D1](assets/workbench_ablation.png)

## Kiến trúc xử lý

1. **Lập chỉ mục ngoại tuyến (`python -m sir.ingest`):**
   - Chuẩn hóa video sang MP4 H.264 tốc độ khung hình cố định 30 fps (`-g 30 -sc_threshold 0 -movflags +faststart`), tách cảnh bằng `PySceneDetect`, trích 1 ảnh/giây kèm mốc `showinfo pts_time` và bù lệch `audio_stream_start_ms` từ `ffprobe`.
   - Mã hóa ảnh bằng `google/siglip2-base-patch16-224` (`vectors.f32.npy` chuẩn hóa L2, đọc qua `mmap`).
   - Tách tiếng nói bằng `Silero-VAD`, nhận dạng lời Việt bằng `PhoWhisper-small` (CTranslate2 FP16) và nhúng ngữ nghĩa câu thoại bằng `dangvantuan/vietnamese-document-embedding` (`text_vectors.f32.npy`).
   - Phát hiện vùng chữ bằng `PP-OCRv5_mobile_det` trong môi trường `.venv-ocr` riêng (tự gom lô theo kích thước khung hình), đọc dấu tiếng Việt bằng `VietOCR` (`vgg_seq2seq` trên GPU) và loại bỏ băng chữ/logo cố định xuất hiện trên `> 60%` số khung có chữ của cùng video.
   - Lưu chỉ mục hai cột `SQLite FTS5` (`tokens_nfc` và `tokens_ascii` gồm cả âm tiết đơn lẫn cặp âm tiết nối gạch dưới) theo cơ chế ghi nguyên tử kèm kiểm tra mã băm `SHA-256` (`python -m sir.check`).
2. **Truy xuất trực tuyến (`sir.search`):**
   - Tách câu truy vấn theo 5 mẫu quan hệ thời gian tiếng Việt trước khi khôi phục dấu bằng mô hình cục bộ `Claví vi-VN v3` kết hợp đối chiếu cặp từ trong chỉ mục ([`docs/Bao-cao-Tim-kiem-Khong-dau.md`](docs/Bao-cao-Tim-kiem-Khong-dau.md)).
   - Hợp nhất hạng RRF trên lưới cửa sổ `8s/4s` giữa 4 nhánh (`image`, `ASR`, `OCR` kèm vùng đệm lân cận `±4s`, và `ASR_SEM`) với trọng số điều chỉnh theo dấu hiệu câu hỏi.
   - Giải chuỗi `k >= 2` sự kiện theo thứ tự bằng quy hoạch động hàng đợi đơn điệu `O(k·T)` (giới hạn khoảng cách `30s`), tinh chỉnh biên 1 giây kẹp theo vết cắt cảnh `PySceneDetect`, ghép các cảnh liên tiếp có chung dòng chữ (`SCENE_OCR`) và xét cổng từ chối hai tầng (`D1`).
3. **Tách kho video ra Google Drive (`sir.drive_media`):**
   - Các tệp `.mp4` và gói ảnh thu nhỏ được đặt trên Google Drive, khai báo ID kèm mã băm `SHA-256` trong [`configs/drive_media.json`](configs/drive_media.json). Khi chạy, hệ thống tự tải về bộ đệm bên ngoài thư mục mã nguồn (`%LOCALAPPDATA%\SceneIntelligenceRetrieval\media_cache`) và phát qua `HTTP 206 Partial Content`.

![Phát video qua HTTP 206 từ bộ đệm Google Drive và bảng điểm thành phần RRF](assets/workbench_drive_stream.png)

## Kết quả trên `Ext-VN-12` (12 video · 36 câu truy vấn)

Đo trên Windows 11, Python 3.12.14, GPU NVIDIA GeForce RTX 2070 (8 GB VRAM), 5 lượt làm nóng và 108 lượt tính giờ xáo trộn. Chi tiết xem tại [`docs/Bao-cao-Thu-nghiem-Ext-VN-12.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-12.md) và [`benchmarks/ext_vn12/`](benchmarks/ext_vn12/).

| Cấu hình | Mô tả | VR@5 | R@5 (tIoU≥0,5) | R@1 (tIoU≥0,5) | R@1 (tIoU≥0,7) | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | Chỉ hình ảnh (`SigLIP 2`) | 26/30 | 13/30 (`43,3%`) | 6/30 (`20,0%`) | 2/30 (`6,7%`) | 0/6 | 6/6 | 0/30 | — |
| `A2` | Chỉ lời nói (`FTS5` + đệm `±4s`) | 26/30 | 17/30 (`56,7%`) | 6/30 (`20,0%`) | 1/30 (`3,3%`) | 0/6 | 6/6 | 0/30 | — |
| `A3` | Chỉ chữ trên hình (`PP-OCRv5 + VietOCR`) | 21/30 | 13/30 (`43,3%`) | 9/30 (`30,0%`) | 4/30 (`13,3%`) | 0/6 | 6/6 | 0/30 | — |
| `B1` | Hợp nhất RRF đều `1:1:1` | 29/30 | 14/30 (`46,7%`) | 8/30 (`26,7%`) | 1/30 (`3,3%`) | 0/6 | 6/6 | 0/30 | — |
| `C1` | RRF thích ứng + ngữ nghĩa lời nói + DP `O(k·T)` | 30/30 | 28/30 (`93,3%`) | 24/30 (`80,0%`) | 14/30 (`46,7%`) | 6/6 | 4/6 | 0/30 | — |
| `C2` | `C1` + tinh chỉnh biên kẹp cảnh `PySceneDetect` | 30/30 | 29/30 (`96,7%`) | 25/30 (`83,3%`) | 20/30 (`66,7%`) | 6/6 | 4/6 | 0/30 | — |
| `D1` | Hệ thống đầy đủ (câu có dấu) | 30/30 | 27/30 (`90,0%`) | 24/30 (`80,0%`) | 20/30 (`66,7%`) | 6/6 | 1/6 | 1/30 | `123,6 ms` |
| `D1` (không dấu) | Hệ thống đầy đủ (câu không dấu + `Claví vi-VN`) | 30/30 | 28/30 (`93,3%`) | 24/30 (`80,0%`) | 22/30 (`73,3%`) | 6/6 | 1/6 | 1/30 | `135,0 ms` |

## Các hạn chế đã ghi nhận

1. **Phụ đề bản tin tách qua nhiều thẻ liên tiếp (`PUB15`, `PUB16`, `PUB17` trên `EXT10`):** Một câu tin dài trong *VOA 60 Asia* được tách thành 3 thẻ phụ đề nối tiếp từ giây 29 đến giây 43. Cửa sổ 8 giây bám vào thẻ giữa `[33s..39s]` nên chỉ đạt `tIoU = 0,438` so với nhãn gộp cả 3 thẻ (hụt ngưỡng `0,5`). Với `PUB17`, số `"18"` chỉ nằm ở thẻ giữa nên ứng viên bao ngoài thiếu thẻ này bị cổng kiểm số từ chối (`1/30` ca từ chối nhầm).
2. **Số đếm viết bằng chữ tiếng Việt trong câu đảo thứ tự (`PUB34` trên `EXT08`):** Bộ kiểm tra số hiện chỉ tách chữ số và mã ký tự (`35`, `38`), chưa quy đổi số viết bằng chữ (`"ba mươi lăm"` so với `"ba mươi tám"`). Khi hai vế câu đảo trùng nhau 10/11 âm tiết và chỉ khác số viết bằng chữ, một vế khớp chéo sang đoạn kia gây ra `1/6` ca báo nhầm.
3. **Từ đồng âm khi gõ không dấu ngoài vốn từ chỉ mục:** Với các cặp từ không xuất hiện đủ hai lần trong lời thoại/OCR của kho, `Claví vi-VN` đôi khi chọn nhầm dấu (`"đứng"` thành `"dựng"`, `"dân cử"` thành `"dân cư"`). Nhánh FTS5 vẫn khớp qua `tokens_ascii` và giao diện hiển thị rõ câu đã thêm dấu để người dùng kiểm tra.

## Chạy nhanh trên Windows PowerShell

```powershell
# 1. Kiểm tra môi trường và chạy 40 bài kiểm thử tự động
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v

# 2. Kiểm tra trạng thái bộ đệm video Google Drive bên ngoài dự án (%LOCALAPPDATA%)
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# 3. Mở máy chủ tìm kiếm trên http://127.0.0.1:8000 (mặc định gắn index/ext-vn-12)
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000
```

Hướng dẫn đầy đủ từng bước (tải trước video ngoại tuyến, chạy lại phép đo dòng lệnh, gán nhãn và lập chỉ mục kho mới) nằm tại [`docs/Huong-dan-Chay-Du-an.md`](docs/Huong-dan-Chay-Du-an.md).

## Giấy phép

Phát hành theo giấy phép [Apache License 2.0](LICENSE) (danh mục thành phần bên thứ ba tại [NOTICE](NOTICE), thông tin trích dẫn tại [CITATION.cff](CITATION.cff)). Tác giả: Đỗ Phú Đạt (`hoalandodat-png`).
