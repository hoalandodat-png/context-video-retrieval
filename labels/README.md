# Thư mục nhãn đánh giá (`labels/`)

- Chứa các tệp nhãn `public_vn_eval.jsonl` (12 câu), `ext_vn12_unseen_eval.jsonl` (24 câu giữ kín), `ext_vn12_eval.jsonl` (36 câu trên kho công khai), cùng vị trí ghi `dev.jsonl` (48 câu) và `test.jsonl` (72 câu).
- Mô-đun `sir.ingest` chặn đọc mọi đường dẫn nằm trong thư mục `labels/` (`PermissionError`); chỉ bộ chấm `sir.evaluate` đọc các tệp này.
