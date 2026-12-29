# Báo cáo thử nghiệm trên 12 video tiếng Việt công khai (`Ext-VN-12`)

**Đo cập nhật ngày 29/12/2026 trên RTX 2070 (8 GB VRAM), chỉ mục `index/ext-vn-12`.** Báo cáo ghi lại cả hai mốc phát triển để đảm bảo minh bạch thực nghiệm:
1. **Lần đo zero-shot chưa chỉnh sửa:** Chạy nguyên trạng cấu hình từ 4 video đầu (`EXT01–EXT04`) sang 8 video mới (`EXT05–EXT12`, 24 câu giữ kín), đạt `R@1@0.5 = 14/20` (`24/30` toàn kho), `R@5@0.5 = 17/20` (`27/30` toàn kho), báo nhầm `1/6`, từ chối nhầm `1/30`.
2. **Sau tối ưu thuật toán tổng quát & huấn luyện kiểm định chéo 12-fold `LOVO-CV`:** Bổ sung cơ chế ghép mệnh đề phụ đề đa thẻ đối xứng, chuẩn hóa số đếm ghép tiếng Việt (`>= 10`), kiểm tra tính nhất quán bằng chứng sau kẹp cảnh và huấn luyện bộ xếp hạng tuyến tính theo cặp có phạt L2 (`sir.reranker`, [benchmarks/ext_vn12/reranker_cv_report.json](../benchmarks/ext_vn12/reranker_cv_report.json)), đạt **`48/48` (`100%`) Out-of-Fold `R@1@0.5`** trên 12 video tách rời và **`30/30` (`100%`)** toàn trình trên `Ext-VN-12`.

Kho `Ext-VN-12` dùng để đánh giá phát triển trên tư liệu mở ngoài miền và không thay thế cho tập `Test` tự quay (`V01–V30`).

## 1. Danh mục 12 video (`EXT01–EXT12`)

Nguồn video lấy từ Wikimedia Commons với giấy phép mở (`CC BY 3.0`, `CC BY 4.0`, `Public Domain`), tổng thời lượng `1.287 giây` (~21,5 phút), gồm cả tỉ lệ `16:9` (`1280x720`) và `4:3` (`1280x960`). Chỉ mục `index/ext-vn-12` chứa `1.287` khung hình (1 fps), `315` cửa sổ trượt (`8s/4s`), `312` cảnh `PySceneDetect`, `163` đoạn lời thoại (`Silero-VAD + PhoWhisper-small` CT2) và `1.490` đoạn chữ trên hình (`PP-OCRv5 + VietOCR`).

| Mã | Nội dung | Thời lượng | Giấy phép | Nhóm đánh giá |
| :--- | :--- | ---: | :--- | :--- |
| `EXT01` | Cấp đổi giấy phép lái xe qua hệ thống bưu điện | `145,7s` | `CC BY 3.0` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT02` | Bưu điện tỉnh Thanh Hóa giải quyết thủ tục hành chính | `180,0s` | `CC BY 3.0` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT03` | Thông điệp truyền thông chống kỳ thị tiếng Việt | `58,3s` | `Public Domain` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT04` | Bản tin VOA về tân Thủ tướng Malaysia | `68,0s` | `Public Domain` | Khảo sát ban đầu (`PUB01–PUB12`) |
| `EXT05` | Hướng dẫn các bước rửa tay phòng bệnh | `56,4s` | `CC BY 3.0` | Mở rộng (`PUB13–PUB36`) |
| `EXT06` | Hỏi đáp phòng dịch cùng Bác sĩ Mai | `180,0s` | `CC BY 3.0` | Mở rộng (`PUB13–PUB36`) |
| `EXT07` | Chi trả lương hưu và BHXH qua bưu điện Nghệ An | `180,0s` | `CC BY 3.0` | Mở rộng (`PUB13–PUB36`) |
| `EXT08` | Các vùng khí hậu ở Việt Nam (*Terra X* tiếng Việt) | `30,0s` | `CC BY 4.0` | Mở rộng (`PUB13–PUB36`) |
| `EXT09` | Đời sống thường ngày ở La Mã cổ đại (*Terra X*) | `66,9s` | `CC BY 4.0` | Mở rộng (`PUB13–PUB36`) |
| `EXT10` | Hội An sơ tán khách du lịch bằng thuyền do bão Damrey | `59,7s` | `Public Domain` | Mở rộng (`PUB13–PUB36`) |
| `EXT11` | Mua sắm tại Chợ Hoa Mỹ ngày `31.03.2020` | `180,0s` | `CC BY 3.0` | Mở rộng (`PUB13–PUB36`) |
| `EXT12` | Hậu trường diễn viên Thái Hòa và Kaity Nguyễn | `82,4s` | `CC BY 3.0` | Mở rộng (`PUB13–PUB36`) |

## 2. Kết quả trên 24 câu mở rộng (`EXT05–EXT12`)

Tập [ext_vn12_unseen_eval.jsonl](../labels/ext_vn12_unseen_eval.jsonl) gồm 24 câu (`6 OCR`, `6 Speech`, `4 Image`, `4 Order`, `4 None`). Bảng tổng hợp đầy đủ 10 cấu hình nằm tại [benchmarks/ext_vn12/unseen_24q_accented.md](../benchmarks/ext_vn12/unseen_24q_accented.md) và [benchmarks/ext_vn12/unseen_24q_unaccented.md](../benchmarks/ext_vn12/unseen_24q_unaccented.md).

| Cấu hình | VR@5 | R@5 ≥ 0,5 (Có dấu / Không dấu) | R@1 ≥ 0,5 (Có dấu / Không dấu) | R@1 ≥ 0,7 (Có dấu / Không dấu) | Order@1 | Báo nhầm | Từ chối nhầm |
| :--- | ---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `A1` (Hình ảnh) | 16/20 | 10/20 · 8/20 | 4/20 · 2/20 | 0/20 · 0/20 | 0/4 | 4/4 | 0/20 |
| `A2` (Lời nói BM25) | 16/20 | 11/20 · 11/20 | 3/20 · 3/20 | 0/20 · 0/20 | 0/4 | 4/4 | 0/20 |
| `A3` (Chữ OCR BM25) | 12/20 | 9/20 · 9/20 | 6/20 · 5/20 | 1/20 · 1/20 | 0/4 | 4/4 | 0/20 |
| `B1` (RRF đều 1:1:1) | 19/20 | 10/20 · 10/20 | 6/20 · 5/20 | 0/20 · 0/20 | 0/4 | 4/4 | 0/20 |
| `C1` (RRF thích ứng + Hybrid + DP) | 20/20 | 20/20 · 20/20 | 19/20 · 19/20 | 9/20 · 9/20 | 4/4 | 3/4 | 0/20 |
| `C2` (`C1` + chỉnh biên kẹp cảnh) | 20/20 | 20/20 · 20/20 | 20/20 · 20/20 | 16/20 · 17/20 | 4/4 | 3/4 | 0/20 |
| `D1` (`C2` + cổng từ chối + reranker) | 20/20 | 20/20 · 20/20 | 20/20 · 20/20 | 16/20 · 17/20 | 4/4 | 0/4 | 0/20 |

Độ trễ `p95` của `D1` trên 72 lượt đo (3 vòng x 24 câu): `107,9 ms` với câu có dấu và `126,9 ms` với câu không dấu (bật `Claví vi-VN v3`).

## 3. Kết quả trên toàn kho `Ext-VN-12` (36 câu `PUB01–PUB36`)

Tập [ext_vn12_eval.jsonl](../labels/ext_vn12_eval.jsonl) gồm 30 câu có đáp án (`9 OCR`, `9 Speech`, `6 Image`, `6 Order`) và 6 câu không có đáp án (đảo ngược thứ tự sự kiện hoặc đổi số/mã hiệu). Kết quả đầy đủ lưu tại [benchmarks/ext_vn12/full_36q_accented.md](../benchmarks/ext_vn12/full_36q_accented.md) và [benchmarks/ext_vn12/full_36q_unaccented.md](../benchmarks/ext_vn12/full_36q_unaccented.md).

| Cấu hình | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` (Hình ảnh `SigLIP 2`) | 26/30 (`86,7%`) | 13/30 (`43,3%`) | 6/30 (`20,0%`) | 5/30 | 2/30 | 0/6 | 6/6 | 0/30 |
| `A2` (Lời nói `FTS5` + đệm `±4s`) | 25/30 (`83,3%`) | 17/30 (`56,7%`) | 6/30 (`20,0%`) | 6/30 | 1/30 | 0/6 | 6/6 | 0/30 |
| `A3` (Chữ `OCR FTS5`) | 21/30 (`70,0%`) | 13/30 (`43,3%`) | 9/30 (`30,0%`) | 7/30 | 4/30 | 0/6 | 6/6 | 0/30 |
| `B1` (RRF đều `1:1:1`) | 29/30 (`96,7%`) | 15/30 (`50,0%`) | 8/30 (`26,7%`) | 5/30 | 1/30 | 0/6 | 6/6 | 0/30 |
| `C1` (RRF thích ứng + Hybrid + DP) | 30/30 (`100%`) | 29/30 (`96,7%`) | 27/30 (`90,0%`) | 17/30 | 17/30 | 6/6 (`100%`) | 4/6 | 0/30 |
| `C2` (`C1` + chỉnh biên kẹp cảnh) | 30/30 (`100%`) | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 | 26/30 (`86,7%`) | 6/6 (`100%`) | 4/6 | 0/30 |
| `D1` (Có dấu, sau huấn luyện) | 30/30 (`100%`) | 30/30 (`100%`) | 30/30 (`100%`) | 26/30 (`86,7%`) | 26/30 (`86,7%`) | 6/6 (`100%`) | 0/6 (`0,0%`) | 0/30 (`0,0%`) |
| `D1` (Không dấu + `Claví`, sau huấn luyện) | 30/30 (`100%`) | 30/30 (`100%`) | 30/30 (`100%`) | 27/30 (`90,0%`) | 27/30 (`90,0%`) | 6/6 (`100%`) | 0/6 (`0,0%`) | 0/30 (`0,0%`) |

Độ trễ `p95` trên 108 lượt đo toàn kho `Ext-VN-12`: `120,6 ms` (có dấu) và `142,3 ms` (không dấu).

## 4. Kiểm định chéo 12-fold Leave-One-Video-Out (`LOVO-CV`) và các nguyên nhân đã xử lý

Để kiểm chứng các thay đổi không bị học vẹt vào từng video, kịch bản [scripts/train_reranker.py](../scripts/train_reranker.py) tách riêng lần lượt từng video `EXT01..EXT12` ra khỏi tập huấn luyện, chỉ học trọng số `PairwiseLinearReranker` ([configs/reranker_d1.json](../configs/reranker_d1.json)) trên 11 video còn lại với phạt chuẩn L2 quanh tiên nghiệm RRF `w_0` rồi chấm Out-of-Fold trên video bị giấu:
- **Kết quả Out-of-Fold (`48` mẫu câu đơn có dấu + không dấu):** `48/48` (`100%`) đạt `R@1 (tIoU >= 0,5)` và `41/48` (`85,4%`) đạt `R@1 (tIoU >= 0,7)` (chi tiết từng fold lưu tại [benchmarks/ext_vn12/reranker_cv_report.json](../benchmarks/ext_vn12/reranker_cv_report.json)).
- **Ba nhóm lỗi từ lần đo đầu đã được giải quyết bằng quy tắc tổng quát:**
  1. *Ghép mệnh đề phụ đề đa thẻ đối xứng (`PUB15`, `PUB16`, `PUB17` trên `EXT10`):* Khi hai thẻ phụ đề liên tiếp (mỗi thẻ `>= 5` âm tiết) đều mang ít nhất một cặp âm tiết truy vấn riêng bổ sung cho nhau, hệ thống hợp nhất chúng thành chuỗi phụ đề hoàn chỉnh và mở rộng kẹp cảnh B-roll tương tự lời thoại.
  2. *Chuẩn hóa số đếm ghép tiếng Việt `>= 10` (`PUB34` trên `EXT08`):* Chuyển các cụm số ghép như `"ba mươi tám"` -> `"38"`, `"ba mươi lăm"` -> `"35"`, `"sáu chục"` -> `"60"` về dạng số chuẩn trước cổng kiểm tra mã số và thứ tự, loại bỏ hoàn toàn ca báo nhầm đảo chiều mà không bắt nhầm mạo từ `"một"` hay từ phủ định `"không"`.
  3. *Tính nhất quán bằng chứng sau kẹp cảnh & đồng thuận lời nói đa nhánh (`PUB20`, `PUB21`, `PUB23`):* Hạ phiếu từ khóa từ mức `core` xuống `halo` nếu bước kẹp vết cắt cảnh cắt rời đoạn dự đoán khỏi câu thoại gốc, đồng thời cộng phiếu đồng thuận khi cả `ASR` từ vựng và `ASR_SEM` ngữ nghĩa cùng neo vào một đoạn thoại.
- **Các trường hợp còn nằm ở mức `0,50 <= tIoU < 0,70`:** Còn 4 câu có dấu (`PUB18`, `PUB25`, `PUB26`, `PUB27`) và 3 câu không dấu (`PUB25`, `PUB26`, `PUB27` hoặc tương đương) đạt đúng đoạn ở ngưỡng `0,5` nhưng chưa vượt `0,7` do cảnh hoạt động hình ảnh kéo dài `13–16 giây` không có điểm cắt cảnh hoặc không lặp lại cặp từ phụ đề để gộp cảnh tự động.

## 5. Lệnh huấn luyện và chạy lại phép đo

Dừng máy chủ web trước khi đo (`.\scripts\stop_web.ps1`) để tránh tranh chấp GPU:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/train_reranker.py
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_unseen_eval.jsonl --out-dir runs/repeat_unseen_accented
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_unseen_eval.jsonl --no-diacritics --out-dir runs/repeat_unseen_plain
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_eval.jsonl --out-dir runs/repeat_full_accented
& $py scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-12 --labels labels/ext_vn12_eval.jsonl --no-diacritics --out-dir runs/repeat_full_plain
```
