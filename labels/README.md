# Thư mục nhãn đánh giá (`labels/`)

- Chứa các tệp nhãn `public_vn_eval.jsonl` (12 câu), `ext_vn12_unseen_eval.jsonl` (24 câu giữ kín), `ext_vn12_eval.jsonl` (36 câu trên kho công khai), cùng vị trí ghi `dev.jsonl` (48 câu) và `test.jsonl` (72 câu).
- `ext_vn24_unseen_eval.jsonl` gồm 36 câu PUB37–PUB72 cho EXT13–EXT24. `ext_vn24_eval.jsonl` ghép 36 câu của Ext-VN-12 và 36 câu mới, theo thứ tự mã câu.
- Các câu mới dựa trên ảnh 1 fps, ASR và OCR, chưa có người thứ hai gán nhãn độc lập. Chỉ dùng cho khảo sát ngoài miền. Không đưa vào Test tự quay.
- Mô-đun `sir.ingest` chặn đọc dữ liệu trong thư mục `labels/`. Chấm bộ mới với trọng số Ext-VN-12 trước khi chạy kiểm định chéo. Lưu trọng số huấn luyện trên 24 video ở đường dẫn riêng.
