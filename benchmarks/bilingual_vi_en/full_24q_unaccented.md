# Đánh giá trên `bilingual-vi-en`

Bộ `queries_no_diacritics.jsonl` gồm 24 truy vấn trên 30 video. Kết quả trên bộ công khai, báo cáo tách riêng khỏi tập Test tự quay.

| Cấu hình | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A1** | 16/20 | 9/20 | 5/20 | 3/20 | 3/20 | 0/2 | 4/4 | 0/20 |
| **A2** | 13/20 | 11/20 | 2/20 | 4/20 | 1/20 | 0/2 | 4/4 | 0/20 |
| **A3** | 13/20 | 10/20 | 7/20 | 4/20 | 2/20 | 0/2 | 4/4 | 0/20 |
| **B1** | 16/20 | 12/20 | 6/20 | 4/20 | 2/20 | 0/2 | 4/4 | 0/20 |
| **B2** | 15/20 | 9/20 | 6/20 | 3/20 | 2/20 | 0/2 | 4/4 | 0/20 |
| **B3** | 16/20 | 11/20 | 7/20 | 4/20 | 3/20 | 0/2 | 4/4 | 0/20 |
| **B4** | 15/20 | 11/20 | 5/20 | 3/20 | 2/20 | 0/2 | 4/4 | 0/20 |
| **C1** | 20/20 | 19/20 | 15/20 | 9/20 | 9/20 | 2/2 | 3/4 | 0/20 |
| **C2** | 20/20 | 18/20 | 17/20 | 14/20 | 13/20 | 2/2 | 3/4 | 0/20 |
| **D1** | 20/20 | 19/20 | 17/20 | 15/20 | 13/20 | 2/2 | 0/4 | 1/20 |

D1 xử lý dấu theo từng câu `{'skipped': 15, 'restored': 7, 'unchanged': 2}`.
D1 bật ghép cảnh liên tiếp.

Độ trễ p95 của D1 là **109.9 ms** trên 72 lượt đo sau 5 lượt làm nóng. Chỉ đo hàm tìm kiếm cục bộ.

Các tệp `A1.jsonl` đến `D1.jsonl` lưu truy vấn, nhãn, kết quả và điểm từng câu. Trong `pair_results`, `null` nghĩa là thiếu câu thuận hoặc câu đảo.
