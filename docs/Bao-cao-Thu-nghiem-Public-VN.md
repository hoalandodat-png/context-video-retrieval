# Tìm đoạn video bằng tiếng Việt trên 4 video công khai

> Báo cáo này lưu kết quả trước khi thêm mô hình khôi phục dấu. [Lần đo tiếp theo](Bao-cao-Tim-kiem-Khong-dau.md) đối chiếu cùng 12 câu có dấu và không dấu trên 10 cấu hình.

**Kết quả ngày 28/12/2026.** Với cấu hình D1, số câu tìm đúng đoạn ở hạng đầu tăng từ **2/10 lên 9/10** tại ngưỡng tIoU 0,5. Cả hai câu mô tả thứ tự sự kiện đều đúng mốc. Hệ thống từ chối đúng cả hai câu không có đáp án.

Đây là kết quả **thử nghiệm trong quá trình phát triển**. Nhóm 12 câu này đã được dùng để phân tích lỗi và sửa thuật toán nên chưa cho biết mức độ chính xác trên video mới. Bộ này có 4 video, trước khi mở rộng sang Ext-VN-12 và Ext-VN-24. Kết quả trên 72 câu Test tự quay vẫn để trống.

## 1. Phương pháp đo

Hai lần chạy dùng cùng chỉ mục `public-vn-v1`, cùng [12 câu và nhãn thời gian](../labels/public_vn_eval.jsonl), cùng 10 tệp YAML. Chỉ mục có 452 khung hình, 110 cửa sổ, 77 đoạn lời nói, 777 đoạn chữ và 129 cảnh. Khâu tìm kiếm nhận nội dung câu hỏi và chỉ mục. Bộ chấm đối chiếu kết quả trả về với nhãn.

Trong 10 câu có đáp án, có 3 câu về chữ trên hình, 3 câu về lời nói, 2 câu về hình ảnh và 2 câu về thứ tự. Hai câu còn lại kiểm tra trường hợp đảo thứ tự hoặc đổi mã số. Mỗi kết quả phải đúng video và đủ độ chồng lấn thời gian với ít nhất một đáp án. tIoU là độ dài phần giao chia cho độ dài phần hợp của hai khoảng thời gian.

| Chỉ số D1 | Trước khi sửa | Sau khi sửa |
|---|---:|---:|
| Đúng video trong 5 video đầu | 10/10 | 10/10 |
| Đúng đoạn hạng 1, tIoU ≥ 0,5 | 2/10 | **9/10** |
| Đúng đoạn trong 5 kết quả đầu, tIoU ≥ 0,5 | 4/10 | **9/10** |
| Đúng đoạn hạng 1, tIoU ≥ 0,7 | 1/10 | **8/10** |
| Đúng đoạn trong 5 kết quả đầu, tIoU ≥ 0,7 | 4/10 | **8/10** |
| Đúng thứ tự và từng mốc ở hạng 1 | 0/2 | **2/2** |
| Báo nhầm khi không có đáp án | 1/2 | **0/2** |
| Từ chối nhầm khi có đáp án | 1/10 | **0/10** |

VR@5 ít có giá trị phân biệt vì kho chỉ có bốn video. Kết quả 0/2 báo nhầm cũng chưa đủ để ước tính tỷ lệ báo nhầm trên một kho lớn.

**Độ trễ D1.** Trên máy dùng RTX 2070, p95 là **97,8 ms**. Sau 5 lượt làm nóng, chương trình xáo trộn 12 câu trong 3 vòng rồi lấy phần tử thứ 35 của 36 số đo tăng dần (đơn vị giây, xuất cục bộ tại `runs/public_vn_v1/D1_latency_s.json`). Phép đo bao gồm mã hóa câu và tìm kiếm cục bộ. Tải mô hình, HTTP, tải video và thời gian tua trên trình duyệt nằm ngoài phép đo.

## 2. Nguyên nhân lỗi và cách sửa

- **Chữ trên nhiều dòng.** Trước đây mỗi cửa sổ chỉ giữ một dòng OCR. PUB03 yêu cầu hai số nằm ở hai dòng khác nhau. Khi dùng trọng số thích ứng, hệ thống gộp các dòng khớp có cùng video và cùng khoảng thời gian, lấy điểm BM25 cao nhất để tránh thưởng lặp. D1 kiểm tra mã số riêng cho từng vế trước khi ghép sự kiện và loại kết quả trùng.
- **Lời nói bị lấn át.** Trước đây một từ trùng ngẫu nhiên cũng nhận phiếu RRF gần bằng cả câu. Ở C1, C2 và D1, `c` là tỷ lệ âm tiết và cặp âm tiết truy vấn khớp sau khi bỏ dấu. Hệ số `s` bằng độ dài phần giao chia cho độ dài khoảng ngắn hơn giữa bằng chứng và cửa sổ. Phiếu từ khóa có trọng số `α × s × c × (1 + 2c)` trước khi chia cho `k + hạng`. Ngoài cửa sổ, `s` lấy trọng số vành đai. Điểm ảnh và ngữ nghĩa lời nói được xét theo mức nổi bật so với trung vị của kho.
- **Mốc sự kiện bị đảo.** Khi có cụm khớp ít nhất 50% số thành phần truy vấn, ít nhất ba âm tiết khác nhau và một cặp âm tiết, hệ thống ưu tiên trung điểm của cụm trong cửa sổ. Các cửa sổ cùng chứa một câu thoại sẽ dùng chung mốc. Quy hoạch động chỉ ghép các mốc tăng dần. C2 và D1 giữ biên lời nói ở hai đầu chuỗi và giữ trọn cảnh ngắn khi ảnh chiếm ưu thế.

Các hệ số trên là lựa chọn thử nghiệm. Chưa thực hiện thí nghiệm tách từng thay đổi để kết luận mức đóng góp riêng. Điểm số và mốc hạng đầu của bảy cấu hình đối chứng A1–A3, B1–B4 giữ nguyên trên 12 câu.

## 3. Kiểm tra từng câu ở cấu hình D1

Các mốc dưới đây tính bằng giây. Cột tIoU ghi mức khớp tốt nhất giữa dự đoán hạng đầu và các đáp án cùng video.

| Câu | Nội dung rút gọn | Video và khoảng dự đoán | tIoU | Kết luận ở ngưỡng 0,5 |
|---|---|---|---:|---|
| PUB01 | Điểm tiếp nhận hồ sơ | EXT01 · 0–7,633 | 0,954 | Đạt |
| PUB02 | Bảng tên và chức vụ | EXT01 · 96–104 | 0,824 | Đạt |
| PUB03 | Bảng thông báo hai số liên hệ | EXT03 · 4–10 | 0,923 | Đạt |
| PUB04 | Các điểm triển khai dịch vụ | EXT01 · 8,975–14,475 | 0,718 | Đạt |
| PUB05 | Bản tin thủ tướng Malaysia | EXT04 · 0,066–8,030 | 0,937 | Đạt |
| PUB06 | Thu hộ tiền phạt | EXT02 · 69,367–74,867 | 0,786 | Đạt |
| PUB07 | Hai cảnh sát phát biểu | EXT03 · 10,500–17,267 | 0,564 | Đạt ở 0,5, trượt ở 0,7 |
| PUB08 | Người dân làm thủ tục bưu điện | EXT02 · 81,533–88,033 | 0,000 | Cần rà soát |
| PUB09 | Tuyên thệ rồi nhắc tuổi | EXT04 · 35,906–47,870 | 0,942 | Đúng hai mốc 39,440 và 45,568 |
| PUB10 | Lượng hồ sơ thường ngày rồi cao điểm | EXT01 · 74,050–85,886 | 0,947 | Đúng hai mốc 77,904 và 84,000 |
| PUB11 | Đảo thứ tự PUB10 | Không trả đoạn | - | Từ chối đúng |
| PUB12 | Lệ phí và số thẻ sai | Không trả đoạn | - | Từ chối đúng |

**PUB08 cần kiểm tra độc lập.** Khung hình `EXT02` ở giây 82 (`EXT02_0082.jpg` trong bộ đệm ảnh) cho thấy người dân đang làm giấy tờ tại bàn tư vấn dịch vụ bưu chính. Ba khoảng chuẩn hiện có là EXT01 từ 16–34 giây và 95–120 giây, EXT02 từ 8–27 giây. Dự đoán không giao với các khoảng này và vẫn được tính là sai. Nên xem lại toàn cảnh trước khi quyết định có bổ sung đáp án ở phiên bản nhãn tiếp theo hay không.

Cặp PUB_P02 có đủ câu thuận và đảo, cả hai đều đạt. PUB_P01 chỉ có câu thuận PUB09. Báo cáo JSON ghi `null` cho cặp thiếu, còn PUB09 vẫn được chấm Order@1.

## 4. Thử thay đổi cách viết

Dùng [bộ sinh biến thể](../scripts/run_robustness_and_error_report.py) và gửi từng câu đến `/api/search` với D1, k = 5. Chỉ dùng câu có đáp án. Các biến thể cùng xuất phát từ 10 câu gốc nên được báo cáo riêng.

| Biến thể | R@1 ≥ 0,5 | R@5 ≥ 0,5 | Order@1 |
|---|---:|---:|---:|
| Bỏ dấu | 6/10 | 7/10 | 2/2 |
| Thêm cụm dẫn "Khúc video quay cảnh..." | 8/10 | 8/10 | 2/2 |
| Viết lại với "sau khi" và "trước khi" | 4/4 | 4/4 | 4/4 |

Khi bỏ dấu, PUB04, PUB06, PUB07 và PUB08 trượt ở hạng đầu. Bộ từ đồng nghĩa hiện chưa khớp từ nào trong 10 câu gốc nên cả 10 biến thể ở hàng thứ hai chỉ thêm cụm dẫn (chi tiết từng câu được xuất cục bộ tại `runs/public_vn_v1/robustness_ext.json`).

## 5. Tệp kiểm chứng cục bộ

- Bảng điểm 10 cấu hình (`runs/public_vn_v1/ablation_ext_summary.md`) và mã băm của chỉ mục, nhãn, mã nguồn, cấu hình (`runs/public_vn_v1/ablation_ext_summary.json`).
- Dự đoán D1 ban đầu (`runs/public_vn_baseline/D1.jsonl`) và dự đoán sau chỉnh sửa (`runs/public_vn_v1/D1.jsonl`). Mỗi dòng chứa nhãn, kết quả trả về và điểm từng câu.
- [Hướng dẫn chạy lại trên PowerShell](Huong-dan-Chay-Du-an.md). Thư mục `runs/` nằm trong `.gitignore` để giữ kho mã nhẹ; khi cần tái lập đầy đủ, chạy lại các lệnh trong hướng dẫn.
