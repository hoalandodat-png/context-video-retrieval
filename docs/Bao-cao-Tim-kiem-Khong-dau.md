# Tìm kiếm video bằng tiếng Việt không dấu

**Đo ngày 28/12/2026 trên 4 video công khai.** D1 tìm đúng đoạn ở hạng đầu cho **9/10 câu không dấu**, tăng 3 câu so với phiên bản trước ở ngưỡng tIoU 0,5. Cả 10 câu có đáp án đều có cùng video, khoảng thời gian và mốc hạng đầu như khi nhập có dấu. Hai câu không có đáp án đều được từ chối đúng.

Đây là khảo sát trong quá trình phát triển. Các câu đã được dùng để phân tích lỗi và điều chỉnh thuật toán. Kết quả chưa cho biết độ chính xác trên video mới hoặc trên bộ Test tự quay.

## Kết quả D1

Cùng [12 nhãn gốc](../labels/public_vn_eval.jsonl) và cùng chỉ mục `public-vn-v1` được dùng cho 4 lượt, mỗi lượt chạy 10 cấu hình A1–D1. Bản [không dấu](../runs/public_vn_ascii_v2/after/queries_no_diacritics.jsonl) viết thường, bỏ dấu, đổi đ thành d và giữ nguyên mã câu, đáp án, loại câu, cặp thứ tự. Mỗi liên kết ở cột đầu mở kết quả của cả 10 cấu hình.

| Câu và phiên bản | Hạng 1 ≥ 0,5 | Top 5 ≥ 0,5 | Hạng 1 ≥ 0,7 | Top 5 ≥ 0,7 | Đúng thứ tự | Báo nhầm | Từ chối nhầm |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Không dấu, bản cũ](../runs/public_vn_ascii_v2/before/ablation_ext_summary.md) | 6/10 | 7/10 | 6/10 | 7/10 | 2/2 | 0/2 | 0/10 |
| [Không dấu, bản mới tắt khôi phục dấu](../runs/public_vn_ascii_v2/lexical/ablation_ext_summary.md) | 6/10 | 7/10 | 6/10 | 7/10 | 2/2 | 0/2 | 0/10 |
| [Không dấu, bản mới bật khôi phục dấu](../runs/public_vn_ascii_v2/after/ablation_ext_summary.md) | **9/10** | **9/10** | **8/10** | **8/10** | 2/2 | 0/2 | 0/10 |
| [Có dấu, bản mới](../runs/public_vn_ascii_v2/accented/ablation_ext_summary.md) | 9/10 | 9/10 | 8/10 | 8/10 | 2/2 | 0/2 | 0/10 |

Một kết quả cần đúng video và đạt ngưỡng tIoU với ít nhất một khoảng chuẩn. tIoU là thời lượng phần giao chia cho thời lượng phần hợp. Hai câu âm được chấm riêng. Cột đúng thứ tự chỉ tính hai câu có nhiều sự kiện. Bật khôi phục dấu gồm cả mô hình và bước đối chiếu với chữ trong video. Phép đo này chưa tách riêng mức đóng góp của hai bước đó.

## Bốn câu trượt ở hạng đầu của phiên bản cũ

Các mốc tính bằng giây, theo [dự đoán cũ](../runs/public_vn_ascii_v2/before/D1.jsonl) và [dự đoán mới](../runs/public_vn_ascii_v2/after/D1.jsonl).

| Câu | Nội dung | Trước | Sau | tIoU mới |
|---|---|---|---|---:|
| PUB04 | Điểm triển khai dịch vụ | EXT02 · 112–119,333 | EXT01 · 8,975–14,475 | 0,718 |
| PUB06 | Thu hộ tiền phạt giao thông | EXT02 · 38,267–44 | EXT02 · 69,367–74,867 | 0,786 |
| PUB07 | Hai cảnh sát phát biểu | EXT01 · 53,400–58,933 | EXT03 · 10,500–17,267 | 0,564 |
| PUB08 | Người dân làm thủ tục bưu điện | EXT02 · 19,967–27,633 | EXT02 · 81,533–88,033 | 0,000 |

**PUB08 vẫn tính sai.** Dự đoán mới giống khi nhập có dấu. [Khung hình ở giây 82](../data/public_vn/thumbs/EXT02_0082.jpg) có cảnh làm giấy tờ, nhưng khoảng này nằm ngoài ba đáp án đã gán. Nhãn được giữ nguyên. PUB07 đạt ngưỡng 0,5 và chưa đạt 0,7.

## Cách xử lý truy vấn

1. [Bộ phân tích tiếng Việt](../sir/vietnamese.py) tách sự kiện trước khi thêm dấu để giữ quan hệ “rồi”, “sau khi”, “trước khi”. Bộ nhận diện chữ trên hình và lời nói hỗ trợ từ khóa không dấu. Câu dài viết hoa toàn bộ không tự động tăng trọng số OCR. Lời yêu cầu như “tìm đoạn video” được lược khi mã hóa ngữ nghĩa.
2. [Mô-đun thêm dấu](../sir/diacritics.py) dùng [Claví vi-VN v3](https://huggingface.co/ai4irl/clavi-accent-restoration) trên máy. Chỉ các vế chưa có dấu và có ít nhất hai từ đủ điều kiện mới qua mô hình. Mỗi chữ chỉ nhận biến thể cùng chữ gốc. Mã chứa số, cụm có gạch nối và chữ viết tắt trong câu thường được giữ nguyên.
3. Hệ thống tìm các cặp từ kề nhau trong lời thoại và chữ trên hình. Chỉ sửa theo chỉ mục nếu có ít nhất hai dòng ủng hộ và các dòng khớp thống nhất cách viết. Nhờ vậy “trieu son” trong PUB04 được khôi phục thành “triệu sơn”.
4. [Thuật toán tìm kiếm](../sir/search.py) dùng bản đã thêm dấu để mã hóa ảnh và ngữ nghĩa lời nói. Tìm từ khóa và kiểm tra mã vẫn dùng câu gốc. C1, C2 và D1 bật tính năng này. Nếu thiếu mô hình, hệ thống dùng câu gốc và trả trạng thái `unavailable`.

D1 đã thêm dấu cho 12/12 câu không dấu và bỏ qua bước này cho 12/12 câu có dấu. Đó là số câu đã được xử lý. Một số từ vẫn sai dấu, chẳng hạn “đứng” thành “dựng” trong PUB07 và “dân cử” thành “dân cư” trong PUB09. Giao diện hiển thị bản dự đoán để người dùng kiểm tra.

## Độ bền với các cách gõ

Cùng 12 câu được dùng lại cho từng kiểu nhập. Cột giữa lấy từ [lần chạy đầu đã có mô hình](../runs/public_vn_ascii_v2/first_pass/typing_variants.json), trước khi điều chỉnh cách nhận biết câu viết hoa và lời mở đầu. Cột cuối lấy từ [lần chạy cuối](../runs/public_vn_ascii_v2/typing_variants.json).

| Kiểu nhập không dấu | Hạng 1 lần đầu ≥ 0,5 | Hạng 1 cuối ≥ 0,5 |
|---|---:|---:|
| Viết hoa toàn bộ | 7/10 | 9/10 |
| Thêm “tim doan video” | 8/10 | 9/10 |
| Giữ nguyên kiểu viết hoa thường | 9/10 | 9/10 |

Ở cả ba kiểu nhập cuối, D1 đúng thứ tự 2/2 và báo nhầm 0/2. [Bộ kiểm tra biến thể hiện có](../runs/public_vn_ascii_v2/robustness_ext.json) đạt 9/10 khi bỏ dấu, 8/10 khi đổi cách diễn đạt và 4/4 khi đổi cú pháp thứ tự. Các biến thể xuất phát từ cùng một bộ câu nên không cộng gộp thành các mẫu độc lập.

## Thời gian và kiểm tra lại

| Lượt đo D1 | Trung vị | p95 |
|---|---:|---:|
| Không dấu, bản cũ | 52,5 ms | 128,3 ms |
| Không dấu, bản mới tắt khôi phục dấu | 42,7 ms | 88,2 ms |
| Không dấu, bản mới bật khôi phục dấu | 59,6 ms | 105,4 ms |
| Có dấu, bản mới | 45,9 ms | 86,7 ms |

Mỗi lượt đo trên RTX 2070 gồm 5 lần làm nóng và 36 lần tính giờ theo 3 vòng xáo trộn. p95 lấy giá trị thứ 35 khi sắp tăng dần. So với cùng phiên bản tắt khôi phục dấu, trung vị tăng **16,9 ms** và p95 tăng **17,2 ms**. Thời gian gồm mã hóa câu và tìm kiếm cục bộ sau khi nạp mô hình. HTTP, phát video và lần nạp đầu nằm ngoài phép đo. Độ trễ dao động theo tải máy.

[Đã kiểm tra lại](../runs/public_vn_ascii_v2/verification.json) 480 cặp truy vấn và cấu hình, 144 số đo độ trễ, mã băm, điểm từng câu và giới hạn mốc video. Điểm và mốc hạng đầu của cả 10 cấu hình trên câu có dấu giữ nguyên so với [lần trước](Bao-cao-Thu-nghiem-Public-VN.md). Kết quả chấm qua web trên [câu không dấu](../runs/public_vn_ascii_v2/after/web_benchmark.json) và [câu có dấu](../runs/public_vn_ascii_v2/accented/web_benchmark.json) khớp với dòng lệnh.

## Chạy lại bằng PowerShell

Từ thư mục dự án, [cài và kiểm tra mô hình](Huong-dan-Chay-Du-an.md) rồi dừng web để dành GPU cho lần đo. Ba lệnh sau dùng mã nguồn hiện tại. Thư mục `before` đã lưu kết quả thực chạy bằng mã nguồn cũ.

```powershell
$python = ".\.venv\Scripts\python.exe"
$common = @("scripts/run_experiments.py", "--mode", "ext-ablation", "--index", "index/public-vn-v1", "--labels", "labels/public_vn_eval.jsonl")
& $python @common --no-diacritics --disable-restoration --out-dir runs/repeat/lexical
& $python @common --no-diacritics --out-dir runs/repeat/after
& $python @common --out-dir runs/repeat/accented
```

Sau khi mở lại web trên `public-vn-v1`, chạy kiểm tra các cách gõ và biến thể qua API cục bộ trong cửa sổ PowerShell thứ hai.

```powershell
.\.venv\Scripts\python.exe scripts/check_search_variants.py --out-dir runs/repeat
```
