# Scene Intelligence Retrieval

Hệ thống truy xuất khoảnh khắc video tiếng Việt chạy cục bộ trên ba nguồn tín hiệu: khung hình, lời thoại và chữ xuất hiện trên hình. Tài liệu tiếng Anh: [README.md](README.md).

Người dùng nhập câu mô tả tự nhiên bằng tiếng Việt (có dấu hoặc không dấu, tả hành động trực quan, diễn đạt lại lời thoại, nêu mã hiệu/chữ trên màn hình, hoặc chuỗi sự kiện có thứ tự như `"A rồi B"`, `"Trước khi B, thì A"`). Hệ thống trả về danh sách đoạn `[start_ms, end_ms)` khớp ngữ cảnh hoặc chủ động từ chối (`no_match`) khi thứ tự sự kiện bị đảo ngược hay mã số trong câu không xuất hiện.

## Ext-VN-24 · 24 video, 72 truy vấn

Chỉ mục mặc định của kho công khai có 2.541 khung hình, 338 đoạn lời nói và 2.360 bản ghi OCR. Web cho phép chấm toàn bộ 72 câu hoặc chỉ [36 câu mới](labels/ext_vn24_unseen_eval.jsonl) của EXT13–EXT24. Cả hai chế độ tìm trên cùng 24 video.

| D1 với trọng số Ext-VN-12 | Top 1 có dấu | Top 1 không dấu | Báo nhầm ở mỗi lượt |
|---|---:|---:|---:|
| 36 câu mới | 25/30 | 22/30 | 0/6 |
| 72 câu gồm cả bộ cũ | 55/60 | 52/60 | 0/12 |

Top 1 tính trên câu có đáp án với tIoU ≥ 0,5. Nhãn mới có hỗ trợ từ ASR, OCR và khung hình, chưa được gán lại độc lập. [Báo cáo, phân tích lỗi và lệnh chạy lại](docs/Bao-cao-Thu-nghiem-Ext-VN-24.md) · [Kết quả 10 cấu hình](benchmarks/ext_vn24/) · [Nguồn video](docs/Nguon-video-Ext-VN-24.md).

## Mốc đối chiếu Ext-VN-12 và tập tự quay

- **Kho công khai `Ext-VN-12`:** 12 video tiếng Việt giấy phép mở (`CC BY 3.0`, `CC BY 4.0`, `Public Domain`) từ Wikimedia Commons, tổng thời lượng `1.287 giây` (~21,5 phút) thuộc 7 nhóm chủ đề, gồm cả khung hình `16:9` lẫn `4:3`, đi kèm 36 câu đánh giá ([`labels/ext_vn12_eval.jsonl`](labels/ext_vn12_eval.jsonl): 30 câu có đáp án và 6 câu bẫy đối kháng).
- **Lần đo chưa chỉnh sửa so với huấn luyện kiểm định chéo `LOVO-CV`:** Ở lần chạy đầu giữ nguyên mã nguồn từ 4 video đầu sang 8 video mới (`EXT05–EXT12`), `D1` đạt `R@1@0.5 = 24/30`, `R@5@0.5 = 27/30`, báo nhầm `1/6`, từ chối nhầm `1/30`. Sau khi phân tích lỗi, bổ sung cơ chế ghép mệnh đề phụ đề liên tiếp, chuẩn hóa số đếm ghép tiếng Việt (`>= 10`) và huấn luyện bộ xếp hạng tuyến tính theo cặp có phạt L2 (`sir.reranker`, `scripts/train_reranker.py`), hệ thống đạt **`48/48` (`100%`) Out-of-Fold `R@1@0.5`** trên 12-fold Leave-One-Video-Out và **`30/30` (`100%`)** toàn trình trên `Ext-VN-12`.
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
   - Các tệp đã đăng ký trên Google Drive có ID và mã băm `SHA-256` trong [`configs/drive_media.json`](configs/drive_media.json). Khi chạy, hệ thống tự tải về bộ đệm bên ngoài thư mục mã nguồn (`%LOCALAPPDATA%\SceneIntelligenceRetrieval\media_cache`) và phát qua `HTTP 206 Partial Content`.

![Phát video qua HTTP 206 từ bộ đệm Google Drive và bảng điểm thành phần RRF](assets/workbench_drive_stream.png)

## Kết quả trên `Ext-VN-12` (12 video · 36 câu truy vấn)

Đo trên Windows 11, Python 3.12.14, GPU NVIDIA GeForce RTX 2070 (8 GB VRAM), 5 lượt làm nóng và 108 lượt tính giờ xáo trộn. Chi tiết xem tại [`docs/Bao-cao-Thu-nghiem-Ext-VN-12.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-12.md) và [`benchmarks/ext_vn12/`](benchmarks/ext_vn12/).

| Cấu hình | Mô tả | VR@5 | R@5 (tIoU≥0,5) | R@1 (tIoU≥0,5) | R@1 (tIoU≥0,7) | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | Chỉ hình ảnh (`SigLIP 2`) | 26/30 | 13/30 (`43,3%`) | 6/30 (`20,0%`) | 2/30 (`6,7%`) | 0/6 | 6/6 | 0/30 | — |
| `A2` | Chỉ lời nói (`FTS5` + đệm `±4s`) | 25/30 | 17/30 (`56,7%`) | 6/30 (`20,0%`) | 1/30 (`3,3%`) | 0/6 | 6/6 | 0/30 | — |
| `A3` | Chỉ chữ trên hình (`PP-OCRv5 + VietOCR`) | 21/30 | 13/30 (`43,3%`) | 9/30 (`30,0%`) | 4/30 (`13,3%`) | 0/6 | 6/6 | 0/30 | — |
| `B1` | Hợp nhất RRF đều `1:1:1` | 29/30 | 15/30 (`50,0%`) | 8/30 (`26,7%`) | 1/30 (`3,3%`) | 0/6 | 6/6 | 0/30 | — |
| `C1` | RRF thích ứng + ngữ nghĩa lời nói + DP `O(k·T)` | 30/30 | 29/30 (`96,7%`) | 27/30 (`90,0%`) | 17/30 (`56,7%`) | 6/6 | 4/6 | 0/30 | — |
| `C2` | `C1` + tinh chỉnh biên kẹp cảnh `PySceneDetect` | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86,7%`) | 6/6 | 4/6 | 0/30 | — |
| `D1` | Hệ thống đầy đủ + bộ xếp hạng cặp (câu có dấu) | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86,7%`) | 6/6 | 0/6 | 0/30 | `120,6 ms` |
| `D1` (không dấu) | Hệ thống đầy đủ (câu không dấu + `Claví vi-VN`) | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 27/30 (`90,0%`) | 6/6 | 0/6 | 0/30 | `142,3 ms` |

## Các hạn chế ở ngưỡng biên gắt (`tIoU >= 0,7`)

1. **Biên thời gian `tIoU >= 0,7` trên cảnh hình ảnh kéo dài (`PUB25`, `PUB26`, `PUB27`) và thẻ mở đầu (`PUB18`):** Toàn bộ 30 câu dương đều đạt `tIoU >= 0,5` ở hạng 1, nhưng còn 4 câu có dấu (3 câu không dấu) nằm trong vùng `tIoU = 0,50..0,69`. Ví dụ ở `EXT08` (`PUB26`, cảnh bản đồ vệ tinh liền mạch 30 giây không có vết cắt cảnh) hoặc `EXT10` (`PUB27`, 4 cảnh thuyền cứu hộ cắt nhanh không lặp cặp từ phụ đề), một cửa sổ 8 giây bao phủ khoảng một nửa thời lượng cảnh (`tIoU = 0,50..0,56`).
2. **Số đếm tiếng Việt một chữ số (`< 10`):** Để tránh từ chối nhầm khi gặp quán từ và từ đồng âm phổ biến (`"một"` làm mạo từ, `"không"` phủ định, `"năm"` chỉ thời gian), bộ chuẩn hóa số viết bằng chữ chỉ áp dụng cho cụm số ghép `>= 10` (`mười + số`, `số + mươi`, `số + chục`, `số + trăm`).
3. **Từ đồng âm khi gõ không dấu ngoài vốn từ chỉ mục:** Với các cặp từ không xuất hiện đủ hai lần trong lời thoại/OCR của kho, `Claví vi-VN` đôi khi chọn nhầm dấu (`"thang gỗ"` thành `"thắng gỗ"` ở `PUB23`, `"dân cử"` thành `"dân cư"` ở `PUB09`). Nhánh FTS5 vẫn khớp qua `tokens_ascii` và giao diện hiển thị rõ câu đã thêm dấu để người dùng kiểm tra.

## Chạy nhanh trên Windows PowerShell

```powershell
# 1. Kiểm tra môi trường và chạy các bài kiểm thử tự động
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v

# 2. Kiểm tra trạng thái bộ đệm video Google Drive bên ngoài dự án (%LOCALAPPDATA%)
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# 3. Mở máy chủ tìm kiếm trên http://127.0.0.1:8000 (mặc định dùng ext-vn-24 nếu chưa có chỉ mục Dev hoặc Test)
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000
```

Nếu máy chưa có video và không truy cập được Drive, có thể dựng bộ đệm từ [nguồn Wikimedia Commons](docs/Nguon-video-Ext-VN-24.md) bằng `.\.venv\Scripts\python.exe scripts\build_public_vn_corpus.py --subset 24 --extract-thumbs` với FFmpeg và FFprobe. Lệnh này cập nhật CSV theo tệp trên máy.

Hướng dẫn đầy đủ từng bước (tải trước video ngoại tuyến, chạy lại phép đo dòng lệnh, gán nhãn và lập chỉ mục kho mới) nằm tại [`docs/Huong-dan-Chay-Du-an.md`](docs/Huong-dan-Chay-Du-an.md).

## Giấy phép

Phát hành theo giấy phép [Apache License 2.0](LICENSE) (danh mục thành phần bên thứ ba tại [NOTICE](NOTICE), thông tin trích dẫn tại [CITATION.cff](CITATION.cff)). Tác giả: Đỗ Phú Đạt (`hoalandodat-png`).
