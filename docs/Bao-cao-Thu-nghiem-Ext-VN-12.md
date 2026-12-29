# Báo cáo thử nghiệm trên 12 video tiếng Việt công khai (`Ext-VN-12`)

**Đo ngày 28/12/2026 trên RTX 2070 (8 GB VRAM), chỉ mục `index/ext-vn-12`.** 8 video bổ sung (`EXT05–EXT12`) và 24 câu truy vấn mới (`PUB13–PUB36`) được chạy đánh giá giữ nguyên toàn bộ mã tìm kiếm và tham số `configs/A1.yaml..D1.yaml` đã cố định từ 4 video khảo sát đầu (`EXT01–EXT04`).

Kho `Ext-VN-12` dùng để kiểm tra độ tổng quát hóa trên tư liệu thực tế ngoài miền và không thay thế cho tập `Test` tự quay (`V01–V30`).

## 1. Danh mục 12 video (`EXT01–EXT12`)

Nguồn video lấy từ Wikimedia Commons với giấy phép mở (`CC BY 3.0`, `CC BY 4.0`, `Public Domain`), tổng thời lượng `1.287 giây` (~21,5 phút), gồm cả tỉ lệ `16:9` (`1280x720`) và `4:3` (`1280x960`). Chỉ mục `index/ext-vn-12` chứa `1.287` khung hình (1 fps), `315` cửa sổ trượt (`8s/4s`), `312` cảnh `PySceneDetect`, `163` đoạn lời thoại (`Silero-VAD + PhoWhisper-small` CT2) và `1.490` đoạn chữ trên hình (`PP-OCRv5 + VietOCR`).

| Mã | Nội dung | Thời lượng | Giấy phép | Nhóm đánh giá |
| :--- | :--- | ---: | :--- | :--- |
| `EXT01` | Cấp đổi giấy phép lái xe qua hệ thống bưu điện | `145,7s` | `CC BY 3.0` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT02` | Bưu điện tỉnh Thanh Hóa giải quyết thủ tục hành chính | `180,0s` | `CC BY 3.0` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT03` | Thông điệp truyền thông chống kỳ thị tiếng Việt | `58,3s` | `Public Domain` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT04` | Bản tin VOA về tân Thủ tướng Malaysia | `68,0s` | `Public Domain` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT05` | Hướng dẫn các bước rửa tay phòng bệnh | `56,4s` | `CC BY 3.0` | Giữ kín (`PUB13–PUB36`) |
| `EXT06` | Hỏi đáp phòng dịch cùng Bác sĩ Mai | `180,0s` | `CC BY 3.0` | Giữ kín (`PUB13–PUB36`) |
| `EXT07` | Chi trả lương hưu và BHXH qua bưu điện Nghệ An | `180,0s` | `CC BY 3.0` | Giữ kín (`PUB13–PUB36`) |
| `EXT08` | Các vùng khí hậu ở Việt Nam (*Terra X* tiếng Việt) | `30,0s` | `CC BY 4.0` | Giữ kín (`PUB13–PUB36`) |
| `EXT09` | Đời sống thường ngày ở La Mã cổ đại (*Terra X*) | `66,9s` | `CC BY 4.0` | Giữ kín (`PUB13–PUB36`) |
| `EXT10` | Hội An sơ tán khách du lịch bằng thuyền do bão Damrey | `59,7s` | `Public Domain` | Giữ kín (`PUB13–PUB36`) |
| `EXT11` | Mua sắm tại Chợ Hoa Mỹ ngày `31.03.2020` | `180,0s` | `CC BY 3.0` | Giữ kín (`PUB13–PUB36`) |
| `EXT12` | Hậu trường diễn viên Thái Hòa và Kaity Nguyễn | `82,4s` | `CC BY 3.0` | Giữ kín (`PUB13–PUB36`) |

## 2. Kết quả trên 24 câu giữ kín (`EXT05–EXT12`)

Tập [ext_vn12_unseen_eval.jsonl](../labels/ext_vn12_unseen_eval.jsonl) gồm 24 câu mới (`6 OCR`, `6 Speech`, `4 Image`, `4 Order`, `4 None`). Bảng tổng hợp đầy đủ 10 cấu hình nằm tại [benchmarks/ext_vn12/unseen_24q_accented.md](../benchmarks/ext_vn12/unseen_24q_accented.md) và [benchmarks/ext_vn12/unseen_24q_unaccented.md](../benchmarks/ext_vn12/unseen_24q_unaccented.md).

| Cấu hình | VR@5 | R@5 ≥ 0,5 (Có dấu / Không dấu) | R@1 ≥ 0,5 (Có dấu / Không dấu) | R@1 ≥ 0,7 (Có dấu / Không dấu) | Order@1 | Báo nhầm | Từ chối nhầm |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `A1` (Hình ảnh) | 16/20 | 10/20 · 8/20 | 4/20 · 2/20 | 0/20 · 0/20 | 0/4 | 4/4 | 0/20 |
| `A2` (Lời nói BM25) | 16/20 | 11/20 · 11/20 | 3/20 · 3/20 | 0/20 · 0/20 | 0/4 | 4/4 | 0/20 |
| `A3` (Chữ OCR BM25) | 12/20 | 9/20 · 9/20 | 6/20 · 5/20 | 1/20 · 1/20 | 0/4 | 4/4 | 0/20 |
| `B1` (RRF đều 1:1:1) | 19/20 | 10/20 · 10/20 | 6/20 · 5/20 | 0/20 · 0/20 | 0/4 | 4/4 | 0/20 |
| `C1` (RRF thích ứng + Hybrid + DP) | 20/20 | 20/20 · 20/20 | 17/20 · 16/20 | 7/20 · 7/20 | 4/4 | 3/4 | 0/20 |
| `C2` (`C1` + chỉnh biên kẹp cảnh) | 20/20 | 19/20 · 20/20 | 15/20 · 15/20 | 10/20 · 12/20 | 4/4 | 3/4 | 0/20 |
| `D1` (`C2` + cổng từ chối 2 tầng) | 20/20 | 17/20 · 18/20 | 14/20 · 14/20 | 10/20 · 12/20 | 4/4 | 1/4 | 1/20 |

Độ trễ `p95` của `D1` trên 72 lượt đo (3 vòng x 24 câu): `117,5 ms` với câu có dấu và `129,0 ms` với câu không dấu (bật `Claví vi-VN v3`).

## 3. Kết quả trên toàn kho `Ext-VN-12` (36 câu `PUB01–PUB36`)

Tập [ext_vn12_eval.jsonl](../labels/ext_vn12_eval.jsonl) gồm 30 câu có đáp án (`9 OCR`, `9 Speech`, `6 Image`, `6 Order`) và 6 câu không có đáp án (đảo ngược thứ tự sự kiện hoặc đổi số/mã hiệu). Kết quả đầy đủ lưu tại [benchmarks/ext_vn12/full_36q_accented.md](../benchmarks/ext_vn12/full_36q_accented.md) và [benchmarks/ext_vn12/full_36q_unaccented.md](../benchmarks/ext_vn12/full_36q_unaccented.md).

| Cấu hình | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` (Hình ảnh `SigLIP 2`) | 26/30 (`86,7%`) | 13/30 (`43,3%`) | 6/30 (`20,0%`) | 5/30 | 2/30 | 0/6 | 6/6 | 0/30 |
| `A2` (Lời nói `FTS5` + đệm `±4s`) | 26/30 (`86,7%`) | 17/30 (`56,7%`) | 6/30 (`20,0%`) | 6/30 | 1/30 | 0/6 | 6/6 | 0/30 |
| `A3` (Chữ `OCR FTS5`) | 21/30 (`70,0%`) | 13/30 (`43,3%`) | 9/30 (`30,0%`) | 7/30 | 4/30 | 0/6 | 6/6 | 0/30 |
| `B1` (RRF đều `1:1:1`) | 29/30 (`96,7%`) | 14/30 (`46,7%`) | 8/30 (`26,7%`) | 4/30 | 1/30 | 0/6 | 6/6 | 0/30 |
| `C1` (RRF thích ứng + Hybrid + DP) | 30/30 (`100%`) | 28/30 (`93,3%`) | 24/30 (`80,0%`) | 16/30 | 14/30 | 6/6 (`100%`) | 4/6 | 0/30 |
| `C2` (`C1` + chỉnh biên kẹp cảnh) | 30/30 (`100%`) | 29/30 (`96,7%`) | 25/30 (`83,3%`) | 22/30 | 20/30 (`66,7%`) | 6/6 (`100%`) | 4/6 | 0/30 |
| `D1` (Có dấu) | 30/30 (`100%`) | 27/30 (`90,0%`) | 24/30 (`80,0%`) | 22/30 (`73,3%`) | 20/30 (`66,7%`) | 6/6 (`100%`) | 1/6 (`16,7%`) | 1/30 (`3,3%`) |
| `D1` (Không dấu + `Claví`) | 30/30 (`100%`) | 28/30 (`93,3%`) | 24/30 (`80,0%`) | 24/30 (`80,0%`) | 22/30 (`73,3%`) | 6/6 (`100%`) | 1/6 (`16,7%`) | 1/30 (`3,3%`) |

Độ trễ `p95` trên 108 lượt đo toàn kho `Ext-VN-12`: `123,6 ms` (có dấu) và `135,0 ms` (không dấu).

## 4. Phân tích các ca lỗi trên tập giữ kín

1. **Câu phụ đề dài tách thành 3 thẻ nối tiếp (`PUB15`, `PUB16`, `PUB17` trên `EXT10`):**
   Trong bản tin *VOA 60 Asia* (`EXT10`), một câu thông tin được cắt thành 3 thẻ chữ hiện nối tiếp mỗi thẻ khoảng 4 giây (`[29s..35s]`, `[35s..39s]`, `[39s..43s]`). Hệ thống tìm đúng video `EXT10` và neo vào thẻ giữa `[33s..39s]`, đạt `tIoU = 0,438` so với khoảng chuẩn `[29s..42,7s]` (thiếu `0,062` để qua mốc `0,5`). Ở `PUB17`, con số `"18"` chỉ xuất hiện trên thẻ giữa `[47s..51s]`; ứng viên bao ngoài không trùm thẻ giữa bị quy tắc `require_number_match` bác bỏ, dẫn đến `1/30` ca từ chối nhầm.
2. **Số đếm viết bằng chữ trong câu bẫy đảo thứ tự (`PUB34` trên `EXT08`):**
   Hai câu bẫy đảo thứ tự `PUB11` và `PUB33` đều được loại đúng (`excluded_by_ordering`). Riêng `PUB34` (*"...nhiệt độ lên tới ba mươi tám độ trước khi ... nhiệt độ lên tới ba mươi lăm độ"*) có hai vế trùng 10/11 âm tiết và số nhiệt độ được viết bằng chữ thay vì chữ số (`35`, `38`). Do hàm tách mã số hiện chưa quy đổi chữ số tiếng Việt sang giá trị số, một vế vẫn khớp sang đoạn kia với độ phủ từ khóa cao (`1/6` ca báo nhầm).
3. **Lỗi gom lô khác tỉ lệ khung hình trong OCR:**
   Khi nạp chung video `16:9` (`1280x720`) và `4:3` (`1280x960` của `EXT05`, `EXT06`), bước `ToBatch` (`np.stack`) của `PaddleX` dừng với `ValueError` nếu một lô chứa hai kích thước ảnh khác nhau. Lỗi này đã được xử lý bằng hàm `_partition_same_shape_batches` trong [scripts/ocr_worker.py](../scripts/ocr_worker.py) và bổ sung kiểm thử hồi quy tại [tests/test_experimental_workbench.py](../tests/test_experimental_workbench.py).

## 5. Lệnh chạy lại phép đo

Dừng máy chủ web trước khi đo (`.\scripts\stop_web.ps1`) để tránh tranh chấp GPU:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_unseen_eval.jsonl --out-dir runs/repeat_unseen_accented
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_unseen_eval.jsonl --no-diacritics --out-dir runs/repeat_unseen_plain
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_eval.jsonl --out-dir runs/repeat_full_accented
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_eval.jsonl --no-diacritics --out-dir runs/repeat_full_plain
```
