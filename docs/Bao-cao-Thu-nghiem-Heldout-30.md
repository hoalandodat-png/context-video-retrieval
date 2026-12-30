# Báo cáo thử nghiệm kiểm định độc lập Heldout-30 (`HO01–HO30`)

Báo cáo này ghi nhận kết quả đánh giá tổng quát hóa không rò rỉ dữ liệu (*zero-shot held-out evaluation*) của hệ thống **Context Video Retrieval** trên 30 video công khai hoàn toàn mới (`HO01–HO30`, trích từ Wikimedia Commons, 0/30 trùng lặp với `EXT01–EXT24` và `EN01–EN06`).

Toàn bộ trọng số xếp hạng (`configs/reranker_d1.json`), cấu hình tham số (`configs/A1.yaml` đến `configs/D1.yaml`) và mã nguồn tìm kiếm (`sir/search.py`) được **giữ nguyên đóng băng** từ tập huấn luyện `Ext-VN-12` và chạy đánh giá đúng 1 lượt trên `heldout-30`, không tinh chỉnh lại bất kỳ ngưỡng hay trọng số nào sau khi xem kết quả.

> Ghi chú tách bạch dữ liệu: `heldout-30` là tập kiểm định độc lập trên video công khai giấy phép mở, báo cáo song song với `Ext-VN-24` / `bilingual-vi-en` và **không** gộp chung hay thay thế cho tập tự quay `V01–V30` (`data/dev.csv`, `data/test.csv`).

---

## 1. Cấu trúc kho video và bộ 60 truy vấn kiểm định

- **Kho video (`data/heldout_30.csv`, [Nguon-video-Heldout-30.md](Nguon-video-Heldout-30.md)):** 30 video chuẩn hóa 30 fps CFR (tối đa 120 giây/video), gồm 20 video bối cảnh/tiếng Việt (`HO01–HO20`) và 10 video khoa học, khí hậu, y tế, hàng không vũ trụ tiếng Anh (`HO21–HO30`).
- **Quy mô chỉ mục (`index/heldout-30`):** 30 video, 2.820 khung hình 1 fps, 687 cửa sổ trượt, 585 cảnh `PySceneDetect`, 305 đoạn lời thoại `ASR` (`mad1999/pho-whisper-small-ct2` cho video thoại thuần Việt; `Systran/faster-whisper-small` chế độ `auto` cho video tiếng Anh và pha song ngữ như `HO20`), 3.625 bản ghi `OCR` (`PP-OCRv5` bước 2 giây + `VietOCR`), nhúng lời thoại bằng `intfloat/multilingual-e5-base`.
- **Hai tầng mã hóa hình ảnh đối chiếu:**
  - Tầng chuẩn `Base-224` (`index/heldout-30`, 10,7 MB): `google/siglip2-base-patch16-224` (768 chiều).
  - Tầng cao `SO400M-384` (`runs/heldout-30-so400m`): `google/siglip2-so400m-patch14-384` (1.152 chiều, FP16), dùng chung toàn bộ lời thoại, OCR và cảnh để cô lập riêng ảnh hưởng của bộ mã hóa ảnh.
- **Bộ nhãn 60 truy vấn cân bằng (`labels/heldout_30_eval.jsonl`):**
  - 12 câu `image` (8 tiếng Việt, 4 tiếng Anh) trên các cảnh thị giác tách biệt.
  - 12 câu `speech` (3 Việt-Việt, 5 Anh-Anh, 4 xuyên ngôn ngữ Việt -> Anh).
  - 12 câu `ocr` (6 tiếng Việt, 6 tiếng Anh) gồm phụ đề, biển hiệu, thông số số liệu.
  - 12 câu `order` (6 tiếng Việt, 6 tiếng Anh, chuỗi 2 sự kiện `A -> B`), trong đó 6 câu gắn cặp `HO_P01` đến `HO_P06`.
  - 12 câu `none` (6 câu đảo thứ tự `B trước A` ghép cặp 1-1 với `HO_P01` đến `HO_P06`, 6 câu sai mã/sai số liệu hoặc chủ đề vắng mặt hoàn toàn).

---

## 2. Kết quả đóng băng trọng số `A1..D1`

### 2.1. Tầng chuẩn `Base-224` (`index/heldout-30`)

Bảng đối chiếu đầy đủ trên bản có dấu gốc ([base224_60q_accented.md](../benchmarks/heldout_30/base224_60q_accented.md)) và bản bỏ toàn bộ dấu tiếng Việt ([base224_60q_unaccented.md](../benchmarks/heldout_30/base224_60q_unaccented.md)):

| Cấu hình | Biến thể | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm (FA) | Từ chối nhầm (FR) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | Có dấu | 46/48 | 28/48 | 9/48 | 9/48 | 3/48 | 0/12 | 12/12 | 0/48 |
| **A2** | Có dấu | 25/48 | 13/48 | 3/48 | 5/48 | 0/48 | 0/12 | 12/12 | 1/48 |
| **A3** | Có dấu | 26/48 | 15/48 | 3/48 | 5/48 | 1/48 | 0/12 | 12/12 | 0/48 |
| **B4** | Có dấu | 46/48 | 21/48 | 9/48 | 9/48 | 2/48 | 0/12 | 12/12 | 0/48 |
| **C1** | Có dấu | 46/48 | 39/48 | 31/48 | 22/48 | 18/48 | 12/12 | 9/12 | 0/48 |
| **C2** | Có dấu | 46/48 | 40/48 | 33/48 | 22/48 | 17/48 | 10/12 | 9/12 | 0/48 |
| **D1** | Có dấu | **46/48** | **35/48** | **28/48** | **19/48** | **14/48** | **8/12** | **2/12** | **5/48** |
| **C2** | Không dấu | 46/48 | 38/48 | 32/48 | 23/48 | 18/48 | 10/12 | 9/12 | 1/48 |
| **D1** | Không dấu | **46/48** | **33/48** | **27/48** | **20/48** | **15/48** | **8/12** | **2/12** | **6/48** |

- Độ trễ p95 của `D1` trên RTX 2070 (180 lượt đo sau 5 lượt làm nóng): **99,1 ms** (có dấu) và **111,9 ms** (không dấu, đã bao gồm khôi phục dấu `Claví vi-VN v3` tự động trên 32 câu tiếng Việt và bỏ qua an toàn 26 câu tiếng Anh).

### 2.2. Tầng cao `SO400M-384` (`runs/heldout-30-so400m`)

Kết quả đối chiếu trên cùng 60 truy vấn ([so400m_60q_accented.md](../benchmarks/heldout_30/so400m_60q_accented.md), [so400m_60q_unaccented.md](../benchmarks/heldout_30/so400m_60q_unaccented.md)):

| Cấu hình | Biến thể | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm (FA) | Từ chối nhầm (FR) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | Có dấu | 47/48 | 28/48 | 8/48 | 9/48 | 2/48 | 0/12 | 12/12 | 0/48 |
| **B4** | Có dấu | 45/48 | 22/48 | 10/48 | 8/48 | 2/48 | 0/12 | 12/12 | 0/48 |
| **C1** | Có dấu | 47/48 | 38/48 | 28/48 | 20/48 | 16/48 | 12/12 | 8/12 | 0/48 |
| **C2** | Có dấu | 47/48 | 38/48 | 33/48 | 23/48 | 19/48 | 10/12 | 8/12 | 0/48 |
| **D1** | Có dấu | **47/48** | **34/48** | **29/48** | **20/48** | **16/48** | **9/12** | **1/12** | **5/48** |
| **C2** | Không dấu | 47/48 | 38/48 | 33/48 | 25/48 | 21/48 | 10/12 | 8/12 | 1/48 |
| **D1** | Không dấu | **47/48** | **34/48** | **29/48** | **22/48** | **18/48** | **9/12** | **1/12** | **6/48** |

- Độ trễ p95 của `D1`: **126,5 ms** (có dấu) và **140,2 ms** (không dấu), vẫn thấp hơn rất xa ngưỡng thời gian thực 500 ms.
- So với `Base-224`, tầng `SO400M-384` giữ vững ưu thế trên dữ liệu hoàn toàn mới: `VR@5` tăng từ **46/48 (95,8%)** lên **47/48 (97,9%)**, `R@1 ≥ 0,7` tăng từ **14/48** lên **16/48** (có dấu) và từ **15/48** lên **18/48** (không dấu), đồng thời giảm báo nhầm từ **2/12** xuống chỉ còn **1/12** (độ chính xác từ chối câu âm đạt **91,7%** không cần huấn luyện lại).

---

## 3. Phân rã theo từng nhóm truy vấn (`D1`, bản có dấu)

| Nhóm truy vấn | Số câu | `Base-224` VR@5 | `Base-224` R@1 ≥ 0,5 | `SO400M-384` VR@5 | `SO400M-384` R@1 ≥ 0,5 | Ghi chú nổi bật |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `image` | 12 | 12/12 | 4/12 | 12/12 | 5/12 | Tìm đúng video 100%, rơi `tIoU` ở cảnh dài 17-21 giây |
| `speech` | 12 | 11/12 | 8/12 | 11/12 | 8/12 | 2 câu bị từ chối nhầm do dấu phẩy tách hàng nghìn |
| `ocr` | 12 | 11/12 | 8/12 | 12/12 | 7/12 | 1 câu bị từ chối nhầm do `0.45 km2` và `180,000` |
| `order` | 12 | 12/12 | 8/12 | 12/12 | 9/12 | `C1` đạt `12/12` `Order@1`; `D1` mất 2 câu vì lỗi số |
| `none` (FA) | 12 | - | FA: 2/12 | - | FA: 1/12 | 6/6 câu sai số/vắng mặt từ chối sạch (0/6 FA) |

---

## 4. Phân tích sai số trung thực và hàm ý cải tiến

Chính vì không điều chỉnh mã nguồn hay trọng số trên `heldout-30`, phép kiểm định này phơi bày rõ 3 điểm nghẽn thực tế khi đưa hệ thống ra kho video mới hoàn toàn:

1. **Chuẩn hóa dấu tách hàng nghìn trong cổng kiểm tra số (`5/5` ca từ chối nhầm của `D1`):** Toàn bộ 5 ca từ chối nhầm (`HOQ17`, `HOQ24`, `HOQ32`, `HOQ38`, `HOQ39`) đều xuất phát từ cùng một lỗi `missing_number_token`. Người hỏi nhập số viết liền (`1400`, `186000`, `3000`), trong khi ASR tiếng Anh xuất định dạng có dấu phẩy (`1,400`, `186,000`) hoặc OCR tiếng Việt dùng dấu chấm (`3.000 mét`, `0.45 km?`). Lỗi này làm mất luôn 2 cặp thuận-đảo `HO_P02` và `HO_P03` dù bộ giải thứ tự `C1` đã bắt trúng cả hai câu thuận (`12/12 Order@1`). Nếu chuẩn hóa chuỗi số bỏ dấu phẩy/chấm phân tách hàng nghìn ở phiên bản sau, `D1` có thể phục hồi ngay 5 câu dương này mà không làm tăng báo nhầm.
2. **Độ dài cửa sổ trượt 8 giây cố định trên các cảnh thị giác dài (`HOQ05`, `HOQ07`, `HOQ09`, `HOQ18`):** Ở cả 4 câu này trên `SO400M-384`, `D1` tìm trúng chính xác video và đặt đoạn dự đoán 8 giây ngay giữa tâm cảnh đáp án (ví dụ `HO14 [75-83s]` nằm trọn trong cảnh cầu vàng `[71,6-88,7s]`, `HO17 [16-24s]` nằm trọn trong cảnh xuống tàu `[6,3-27,4s]`, `HO19 [51,5-59,5s]` nằm trọn trong cảnh hang động `[45-63,8s]`). Do độ dài cảnh thật lớn hơn gấp đôi cửa sổ 8 giây, `tIoU` bị chặn ở mức `0,38-0,47` (sát ngưỡng `0,50`). Kết hợp mô tả cảnh VLM hoặc mở rộng gom cảnh thích ứng theo đường cong cosine dài hơn sẽ xử lý trực tiếp nhóm lỗi biên này.
3. **Báo nhầm duy nhất trên câu đảo thứ tự có từ khóa chồng lấn (`HOQ49` / `HO_P01`):** Trong `HO01`, phụ đề OCR của bước 6 và bước 7 xuất hiện liền kề với cùng cụm `"giấy bạc"`, khiến câu đảo thứ tự vẫn tìm được cửa sổ ngắn `[66,4-70,0s]` khớp cả hai vế. Trong khi đó, 6/6 câu âm sai số liệu hoặc vắng mặt chủ đề (`HOQ55–HOQ60`) đều bị từ chối tuyệt đối (`0/6` FA) trên cả hai tầng mô hình.

---

## 5. Kết luận cho bảo vệ đồ án

- Trên 30 video độc lập chưa từng xuất hiện trong quá trình xây dựng và tinh chỉnh hệ thống, cấu hình đóng băng `D1` vẫn duy trì **VR@5 = 95,8% (Base-224)** và **97,9% (SO400M-384)**, **từ chối 91,7% truy vấn âm (`1/12` FA trên SO400M-384, `0/6` trên sai số/vắng mặt)**, giữ ổn định khi bỏ dấu tiếng Việt (khôi phục chính xác 32 câu Việt và không làm hỏng 26 câu Anh) với độ trễ p95 chỉ **99-140 ms**.
- Đường cong cắt thành phần `A1..D1` lặp lại nhất quán quy luật đã quan sát trên `Ext-VN-24`: hợp nhất đa phương thức + quy hoạch động thứ tự thời gian (`C1`) nhảy vọt `R@1 ≥ 0,5` từ `9-10/48` lên `28-31/48` và `Order@1` từ `0/12` lên `12/12`, tinh chỉnh biên (`C2`) đẩy `R@1 ≥ 0,5` lên `33/48`, còn cổng từ chối + xếp hạng (`D1`) kéo báo nhầm từ `8-9/12` xuống `1-2/12`.
