# Context Video Retrieval

Hệ thống truy xuất khoảnh khắc video song ngữ Việt–Anh chạy cục bộ trên ba nguồn tín hiệu: khung hình, lời thoại và chữ xuất hiện trên hình. Bản tiếng Anh: [README.md](README.md).

Người dùng nhập câu mô tả bằng tiếng Việt (có dấu hoặc không dấu), tiếng Anh hoặc pha trộn Việt–Anh về hành động trực quan, lời thoại diễn đạt lại, chữ/mã số trên màn hình hoặc chuỗi sự kiện có thứ tự (`"A rồi B"`, `"Trước khi B, thì A"`, `"After A, B"`). Hệ thống trả về danh sách đoạn `[start_ms, end_ms)` hoặc từ chối (`no_match`) khi thứ tự sự kiện bị đảo ngược hay mã số yêu cầu không tồn tại.

## Hai tầng chỉ mục song ngữ (`bilingual-so400m-vlm` & `bilingual-vi-en`, 30 video)

Kho mã cung cấp sẵn hai tầng chỉ mục song ngữ 30 video (`EXT01–EXT24` tiếng Việt + `EN01–EN06` tiếng Anh, [`docs/Nguon-video-Bilingual-VI-EN.md`](docs/Nguon-video-Bilingual-VI-EN.md)), chuyển đổi trực tiếp trên thanh tiêu đề giao diện web:

1. **`index/bilingual-so400m-vlm` (tầng nâng cấp mặc định, `17,5 MB`):** Mã hóa toàn bộ 2.971 khung hình ở độ phân giải `384×384` bằng `google/siglip2-so400m-patch14-384` (1.152 chiều, FP16) kết hợp **166 mô tả cảnh song ngữ thực tế** sinh ngoại tuyến bằng `Qwen2.5-VL-7B-Instruct` (4-bit NF4 trên RTX 2070, nhúng cùng 416 đoạn lời nói qua `intfloat/multilingual-e5-base`). Trên cấu hình thuần ảnh `A1` (`Ext-VN-24`), `SO400M-384` nâng `R@5@0.5` từ `23/60` lên `27/60` (`+6,7%`), giải quyết ca hình ảnh không lời thoại như `PUB55` (`EXT16`, đạt `R@1 ≥ 0,7`), đồng thời hiển thị tức thì mô tả `Qwen2.5-VL-7B` trong thẻ **Video ↔ Mô tả** mà không cần nạp VLM lúc chạy web (~`2,9 GB` VRAM, `p95 = 159,8 ms`, `20/20` `VR@5`, `18/20` `R@1@0.5`, `14/20` `R@1@0.7`, `2/2` `Order@1`, `0/4` báo nhầm trên `bilingual-24`, `27/30` = `90,0%` trên 36 câu ẩn `Ext-VN-24`). Xem báo cáo đối sánh đầy đủ tại [`docs/Bao-cao-Nang-tang-SO400M-VLM.md`](docs/Bao-cao-Nang-tang-SO400M-VLM.md) và [`benchmarks/bilingual_so400m_vlm/`](benchmarks/bilingual_so400m_vlm/).
2. **`index/bilingual-vi-en` (tầng chuẩn nhẹ `Base-224`, `12,6 MB`):** Dùng `google/siglip2-base-patch16-224` (768 chiều) + `intfloat/multilingual-e5-base` (~`1,7 GB` VRAM, `p95 = 113,9 ms`), đạt `20/20` (`100%`) `VR@5`, `19/20` (`95,0%`) `R@1@0.5`, `14/20` (`70,0%`) `R@1@0.7`, `2/2` `Order@1`, `0/4` báo nhầm và `0/20` từ chối nhầm ([`docs/Bao-cao-Thu-nghiem-Bilingual-VI-EN.md`](docs/Bao-cao-Thu-nghiem-Bilingual-VI-EN.md), [`benchmarks/bilingual_vi_en/`](benchmarks/bilingual_vi_en/)). Giao diện web tích hợp sẵn **Chạy ngẫu nhiên** (`POST /api/random-rounds`) và **Video ↔ Mô tả** hai chiều qua `HTTP 206`.

## Kiểm định tổng quát hóa độc lập `Heldout-30` (30 video mới, 60 truy vấn)

Để kiểm chứng khả năng tổng quát hóa hoàn toàn không rò rỉ dữ liệu, chỉ mục [`index/heldout-30`](index/heldout-30) lập chỉ mục 30 video công khai mới từ Wikimedia Commons (`HO01–HO30`, trùng lặp `0/30` với `EXT01–EXT24` và `EN01–EN06`, [`docs/Nguon-video-Heldout-30.md`](docs/Nguon-video-Heldout-30.md)) và chấm đóng băng đúng 1 lượt trên 60 câu cân bằng ([`labels/heldout_30_eval.jsonl`](labels/heldout_30_eval.jsonl): 12 câu cho mỗi loại `image`, `speech`, `ocr`, `order`, `none`, gồm 6 cặp thuận-đảo `HO_P01–HO_P06`) mà không tinh chỉnh lại mã nguồn hay trọng số từ `Ext-VN-12`:

| Tầng mô hình (giữ nguyên trọng số `Ext-VN-12`) | Cấu hình | VR@5 | R@5 (≥0,5) | R@1 (≥0,5) | R@1 (≥0,7) | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Base-224` (`index/heldout-30`, có dấu) | `C2` | 46/48 | 40/48 | 33/48 | 17/48 | 10/12 | 9/12 | 0/48 | - |
| `Base-224` (`index/heldout-30`, có dấu) | `D1` | **46/48** (`95,8%`) | 35/48 | 28/48 | 14/48 | 8/12 | **2/12** | 5/48 | `99,1 ms` |
| `Base-224` (`index/heldout-30`, không dấu) | `D1` | **46/48** (`95,8%`) | 33/48 | 27/48 | 15/48 | 8/12 | **2/12** | 6/48 | `111,9 ms` |
| `SO400M-384` (`runs/heldout-30-so400m`, có dấu) | `D1` | **47/48** (`97,9%`) | 34/48 | **29/48** | **16/48** | **9/12** | **1/12** | 5/48 | `126,5 ms` |
| `SO400M-384` (`runs/heldout-30-so400m`, không dấu) | `D1` | **47/48** (`97,9%`) | 34/48 | **29/48** | **18/48** | **9/12** | **1/12** | 6/48 | `140,2 ms` |

Cả 6/6 câu âm sai số liệu hoặc vắng mặt chủ đề đều bị từ chối sạch (`0/6` báo nhầm), trong khi cả 5 ca từ chối nhầm của `D1` đều đến từ định dạng dấu phẩy/chấm tách hàng nghìn (`1400` so với `1,400` / `3.000`). Chi tiết phân tích sai số: [`docs/Bao-cao-Thu-nghiem-Heldout-30.md`](docs/Bao-cao-Thu-nghiem-Heldout-30.md), [`benchmarks/heldout_30/`](benchmarks/heldout_30/).

## Đánh giá trên kho công khai `Ext-VN-24` (24 video, 72 truy vấn)

Chỉ mục tiếng Việt (`index/ext-vn-24`) gồm 24 video từ Wikimedia Commons (42 phút 22 giây), 2.541 khung hình ở 1 fps, 620 cửa sổ trượt, 612 cảnh `PySceneDetect`, 338 đoạn lời nói `PhoWhisper` và 2.360 dòng chữ `VietOCR`. Giao diện web cho phép chấm cả 72 câu ([`labels/ext_vn24_eval.jsonl`](labels/ext_vn24_eval.jsonl)) hoặc riêng 36 câu mới của `EXT13–EXT24` ([`labels/ext_vn24_unseen_eval.jsonl`](labels/ext_vn24_unseen_eval.jsonl)) trên cùng 24 video bằng cấu hình `D1` giữ nguyên trọng số từ `Ext-VN-12`.

| Bộ câu (`D1`, trọng số `Ext-VN-12`) | Có dấu `R@1 ≥ 0,5` | Không dấu `R@1 ≥ 0,5` | Có dấu `R@1 ≥ 0,7` | Order@1 | Báo nhầm | Từ chối nhầm | `p95` (có dấu / không dấu) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 36 câu mới (`PUB37–PUB72`) | 27/30 (`90,0%`) | 24/30 (`80,0%`) | 19/30 (`63,3%`) | 6/6 | 0/6 | 0/30 | `126,3 / 136,7 ms` |
| Toàn bộ 72 câu (`PUB01–PUB72`) | 57/60 (`95,0%`) | 54/60 (`90,0%`) | 45/60 (`75,0%`) | 12/12 | 0/12 | 0/60 | `130,7 / 150,6 ms` |

`R@1` tính trên câu có đáp án với `tIoU >= 0,5` (hoặc `0,7`). Các nhãn mới của `EXT13–EXT24` được soạn có tham chiếu khung hình 1 fps và dữ liệu ASR/OCR, chưa qua gán lại độc lập. Xem chi tiết 10 cấu hình, phân tích ca trượt và kiểm định chéo 24-fold `LOVO-CV` tại [`docs/Bao-cao-Thu-nghiem-Ext-VN-24.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-24.md), [`benchmarks/ext_vn24/`](benchmarks/ext_vn24/) và [`docs/Nguon-video-Ext-VN-24.md`](docs/Nguon-video-Ext-VN-24.md).

![Giao diện tìm kiếm và bảng chấm đối sánh 10 cấu hình A1-D1](assets/ui_benchmark_bilingual.png)

## Đối sánh 10 cấu hình trên `Ext-VN-12` (12 video, 36 truy vấn)

Kho `Ext-VN-12` (`EXT01–EXT12`, 21,5 phút, 30 câu dương và 6 câu âm) được dùng để phát triển pipeline và khớp trọng số bộ xếp hạng cặp 10 đặc trưng (`configs/reranker_d1.json`). Ở lần chạy đầu giữ nguyên mã nguồn sang 8 video bổ sung (`EXT05–EXT12`), `D1` đạt `24/30` `R@1@0.5` (`14/20` trên 8 video mới), báo nhầm `1/6`. Sau khi thêm cơ chế ghép mệnh đề phụ đề liên tiếp, chuẩn hóa số đếm ghép tiếng Việt (`>= 10`), kiểm tra nhất quán phiếu sau kẹp cảnh và huấn luyện bộ xếp hạng tuyến tính có phạt L2, kiểm định chéo 12-fold `LOVO-CV` đạt `48/48` (`100%`) Out-of-Fold `R@1@0.5` (`41/48` ở `tIoU >= 0,7`).

Đo trên Windows 11, Python 3.12.14, GPU NVIDIA GeForce RTX 2070 (8 GB VRAM), 5 lượt làm nóng và 108 lượt tính giờ xáo trộn ([`docs/Bao-cao-Thu-nghiem-Ext-VN-12.md`](docs/Bao-cao-Thu-nghiem-Ext-VN-12.md), [`benchmarks/ext_vn12/`](benchmarks/ext_vn12/)):

| Cấu hình | Thành phần | VR@5 | R@5 (≥0,5) | R@1 (≥0,5) | R@1 (≥0,7) | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` | Chỉ hình ảnh (`SigLIP 2`) | 26/30 | 13/30 (`43,3%`) | 6/30 (`20,0%`) | 2/30 (`6,7%`) | 0/6 | 6/6 | 0/30 | - |
| `A2` | Chỉ lời nói (`FTS5` + đệm `±4s`) | 25/30 | 17/30 (`56,7%`) | 6/30 (`20,0%`) | 1/30 (`3,3%`) | 0/6 | 6/6 | 0/30 | - |
| `A3` | Chỉ chữ trên hình (`PP-OCRv5 + VietOCR`) | 21/30 | 13/30 (`43,3%`) | 9/30 (`30,0%`) | 4/30 (`13,3%`) | 0/6 | 6/6 | 0/30 | - |
| `B1` | Hợp nhất RRF đều `1:1:1` | 29/30 | 15/30 (`50,0%`) | 8/30 (`26,7%`) | 1/30 (`3,3%`) | 0/6 | 6/6 | 0/30 | - |
| `C1` | RRF thích ứng + ngữ nghĩa lời nói + DP `O(k·T)` | 30/30 | 29/30 (`96,7%`) | 27/30 (`90,0%`) | 17/30 (`56,7%`) | 6/6 | 4/6 | 0/30 | - |
| `C2` | `C1` + tinh chỉnh biên kẹp cảnh `PySceneDetect` | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86,7%`) | 6/6 | 4/6 | 0/30 | - |
| `D1` | `C2` + từ chối hai tầng + xếp hạng cặp (có dấu) | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86,7%`) | 6/6 | 0/6 | 0/30 | `120,6 ms` |
| `D1` (không dấu) | `D1` trên câu không dấu + `Claví vi-VN` | 30/30 | 30/30 (`100%`) | 30/30 (`100%`) | 27/30 (`90,0%`) | 6/6 | 0/6 | 0/30 | `142,3 ms` |

Danh mục `data/dev.csv`, `data/test.csv`, công cụ gán nhãn `python -m sir.labeler` và kịch bản kiểm tra gán lại mù sau 48 giờ (`scripts/validate_corpus_and_labels.py`) dành riêng cho kho 30 video tự quay (`V01–V30`). Các bộ `Ext-VN-*` chỉ dùng cho đánh giá mở và không thay thế tập `Test` tự quay.

## Kiến trúc xử lý

1. **Lập chỉ mục ngoại tuyến (`python -m sir.ingest`):**
   - Chuẩn hóa video sang MP4 H.264 30 fps CFR (`-g 30 -sc_threshold 0 -movflags +faststart`), tách cảnh bằng `PySceneDetect`, trích 1 ảnh/giây kèm mốc `showinfo pts_time` và bù lệch `audio_stream_start_ms` từ `ffprobe`.
   - Mã hóa ảnh bằng `google/siglip2-base-patch16-224` (`vectors.f32.npy` chuẩn hóa L2, đọc qua `mmap`).
   - Tách tiếng nói bằng `Silero-VAD`, nhận dạng lời Việt bằng `PhoWhisper-small` (CTranslate2 FP16) và nhúng ngữ nghĩa câu thoại bằng `dangvantuan/vietnamese-document-embedding` (`text_vectors.f32.npy`).
   - Phát hiện vùng chữ bằng `PP-OCRv5_mobile_det` trong môi trường `.venv-ocr` riêng (gom lô theo kích thước khung hình cho video `16:9` và `4:3`), đọc dấu bằng `VietOCR` (`vgg_seq2seq` trên GPU) và loại bỏ băng chữ/logo xuất hiện trên `> 60%` số khung có chữ của cùng video.
   - Ghi nguyên tử SQLite FTS5 hai cột (`tokens_nfc`, `tokens_ascii` gồm âm tiết đơn và cặp âm tiết nối gạch dưới) kèm kiểm tra mã băm `SHA-256` (`python -m sir.check`).
2. **Truy xuất trực tuyến và song ngữ (`sir.search`, `sir.bilingual`):**
   - Nhận diện ngôn ngữ câu hỏi (`vi`, `en`, `mixed`), tách chuỗi theo cả 5 mẫu thời gian tiếng Việt lẫn tiếng Anh (`after`, `before`, `then`, `followed by`); bỏ qua `Claví vi-VN v3` với tiếng Anh và bảo vệ từ tiếng Anh trong câu pha trộn ([`docs/Bao-cao-Tim-kiem-Khong-dau.md`](docs/Bao-cao-Tim-kiem-Khong-dau.md)).
   - Hợp nhất RRF trên cửa sổ `8s/4s` giữa 4 nhánh (`image`, `ASR`, `OCR` kèm vùng đệm `±4s`, và `ASR_SEM`) kèm cầu từ vựng ngoại tuyến cho truy vấn tiếng Anh và bộ xếp hạng lại cặp (`sir.reranker`).
   - Giải chuỗi `k >= 2` sự kiện bằng quy hoạch động `O(k·T)` (giới hạn giãn cách `30s`), tinh chỉnh biên 1 giây kẹp theo `PySceneDetect`, ghép các cảnh liền nhau có chung dòng chữ (`SCENE_OCR`) và áp dụng cổng từ chối hai tầng (`D1`, tách riêng `CAPTION` khỏi cổng kiểm tra mã số).
3. **Truy vấn ngược và chuyển đổi hai chiều Video ↔ Mô tả (`sir.reverse`, `sir.describe`):**
   - Tìm ngược bằng ảnh ngoài hoặc ảnh+chữ (`POST /api/search/by-image`), căn chỉnh chuỗi khung hình cho clip ngắn (`POST /api/search/by-clip`) và trích hồ sơ bằng chứng ngược cho bất kỳ đoạn video nào (`POST /api/explain-segment`).
   - **Video → Mô tả & ngược lại (`Mô tả → Video`):** Sinh mô tả 2 tầng cho video trong kho (`POST /api/describe/{vid}`) hoặc phân tích trực tiếp tệp video tải lên từ máy (`POST /api/describe/upload`) ở chế độ trích rút `0 VRAM` hoặc VLM cục bộ, đồng thời tìm ngược từ đoạn mô tả tự do nhiều câu ra video khớp (`POST /api/search/by-description`).
4. **Kho video trên Google Drive (`sir.drive_media`):**
   - Tệp [`configs/drive_media.json`](configs/drive_media.json) lưu mã tệp và `SHA-256` cho video cùng gói ảnh thu nhỏ. Ứng dụng lưu bộ đệm ngoài thư mục dự án (`%LOCALAPPDATA%\ContextVideoRetrieval\media_cache`) và phát qua `HTTP 206 Partial Content`.

![Phát video HTTP 206 trên chỉ mục bilingual-so400m-vlm kèm bằng chứng Qwen2.5-VL và phiếu RRF](assets/ui_search_playback.png)

## Các giới hạn hiện tại

1. **Biên thời gian gắt (`tIoU >= 0,7`) trên cảnh kéo dài:** Một số cảnh hình ảnh không có vết cắt cảnh (`PUB26`, bản đồ vệ tinh 30 giây) hoặc cắt B-roll nhanh không lặp chữ (`PUB27`, `PUB58`, `PUB65`) tìm đúng video nhưng dừng ở `tIoU = 0,49–0,56`.
2. **Số đếm tiếng Việt một chữ số (`< 10`):** Bộ chuẩn hóa số viết bằng chữ chỉ áp dụng cho cụm số ghép `>= 10` để tránh từ chối nhầm khi gặp các từ đồng âm thông dụng (`"một"`, `"không"`, `"năm"`).
3. **Từ đồng âm khi gõ không dấu ngoài vốn từ chỉ mục:** Khi cặp từ không xuất hiện đủ hai lần trong lời thoại/OCR, `Claví vi-VN` đôi khi chọn sai dấu (`"Đà Nẵng"` thành `"đã nâng"` ở `PUB37`, `"kiệu có rèm"` thành `"kiệu cỏ rèm"` ở `PUB59`). Nhánh FTS5 vẫn tìm qua `tokens_ascii` và giao diện hiển thị câu đã thêm dấu để người dùng đối chiếu.

## Chạy nhanh trên Windows PowerShell

```powershell
# 1. Kiểm tra môi trường và chạy kiểm thử tự động
.\.venv\Scripts\python.exe -m sir.diagnostics --env
.\.venv\Scripts\pytest.exe -v

# 2. Kiểm tra cấu hình Google Drive và bộ đệm ngoài dự án
.\.venv\Scripts\python.exe scripts\sync_drive_media.py --status

# 3. Mở giao diện web trên http://127.0.0.1:8000 (mặc định mở bilingual-so400m-vlm; đổi nhanh sang bilingual-vi-en / ext-vn-24 trên thanh đầu trang)
.\.venv\Scripts\python.exe -m uvicorn sir.api:app --host 127.0.0.1 --port 8000
```

Nếu chưa truy cập được Drive, có thể dựng lại bộ đệm MP4 và ảnh từ [nguồn Wikimedia Commons](docs/Nguon-video-Ext-VN-24.md) bằng `.\.venv\Scripts\python.exe scripts\build_public_vn_corpus.py --subset 24 --extract-thumbs` (cần FFmpeg và FFprobe). Hướng dẫn đầy đủ nằm tại [`docs/Huong-dan-Chay-Du-an.md`](docs/Huong-dan-Chay-Du-an.md).

## Giấy phép

Phát hành theo [Apache License 2.0](LICENSE) (danh mục thành phần bên thứ ba tại [NOTICE](NOTICE), thông tin trích dẫn tại [CITATION.cff](CITATION.cff)). Tác giả: Đỗ Phú Đạt (`hoalandodat-png`).
