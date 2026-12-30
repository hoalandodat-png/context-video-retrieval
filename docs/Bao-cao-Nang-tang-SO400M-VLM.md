# Đánh giá nâng tầng `SigLIP2-SO400M-384` + `Qwen2.5-VL-7B` (4-bit)

Báo cáo này đối chiếu tầng nhẹ mặc định cũ (`SigLIP2-Base-224`, 768 chiều) với tầng nâng cấp (`SigLIP2-SO400M-384`, 1.152 chiều, kèm 166 mô tả cảnh song ngữ sinh trực tiếp từ `Qwen2.5-VL-7B-Instruct` lượng tử hóa 4-bit NF4) trên cùng kho 30 video (`EXT01–EXT24` và `EN01–EN06`), dùng chung cấu hình `D1` với trọng số khóa từ `Ext-VN-12`.

## 1. Môi trường đo và cách dựng chỉ mục

Quá trình dựng chỉ mục chạy trên Windows 11, Python 3.12.14, GPU NVIDIA GeForce RTX 2070 (8 GB VRAM, kiến trúc Turing `sm_75`). Kịch bản [`scripts/build_so400m_vlm_index.py`](../scripts/build_so400m_vlm_index.py) tách thành ba pha chạy tuần tự và giải phóng VRAM giữa các pha để không tràn bộ nhớ 8 GB:

1. Sinh mô tả cảnh bằng `unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit` (Apache 2.0): nạp toàn bộ trọng số lên `cuda:0` (`6.609 MiB` VRAM), chuyển `compute_dtype` của 196 lớp `Linear4bit` sang `float16` để dùng Tensor Core trên RTX 2070 (~`10,1 tok/s`). Với từng cảnh đã gom từ `PySceneDetect`, mô hình đọc dải ảnh ghép 4 khung hình kèm ngữ cảnh ASR/OCR và sinh `166` mô tả song ngữ (`caption_vi || caption_en`) cho đủ 30 video trong `1.012,1 giây` (~16,9 phút).
2. Mã hóa khung hình độ phân giải `384×384` bằng `google/siglip2-so400m-patch14-384` (Apache 2.0, FP16): xuất ma trận `vectors.f32.npy` kích thước `(2971, 1152)` (`13,69 MB`).
3. Nhúng ngữ nghĩa bằng `intfloat/multilingual-e5-base` cho cả 416 đoạn `ASR` và 166 mô tả `CAPTION` (`582 × 768`), ghi nguyên tử vào [`index/bilingual-so400m-vlm/`](../index/bilingual-so400m-vlm/) (`17,5 MB` tổng dung lượng) và khóa mã băm `SHA-256`.

Trong tầng tìm kiếm (`sir/search.py`), phân phối cosine của `ASR_SEM` và `CAPTION_SEM` được chuẩn hóa tách biệt. Kênh `CAPTION` không cập nhật `best_lexical_cov`, không nới biên cảnh và bị loại khỏi cổng xác minh mã số `missing_number_token` của `D1` để tránh ảo giác số từ VLM. Với truy vấn chuỗi đa mệnh đề (`k >= 2`), vùng đệm `halo ±4s` được tắt để bằng chứng ở vế sau không lọt ngược sang cửa sổ vế trước.

## 2. Kết quả đối sánh

### 2.1. Kho song ngữ 30 video (`labels/bilingual_vi_en_eval.jsonl`, 24 truy vấn)

| Chỉ mục (`D1`) | Bộ mã hóa ảnh & VLM | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bilingual-vi-en` | `SigLIP2-Base-224` (768d) | 20/20 | 19/20 | **19/20 (`95,0%`)** | 14/20 (`70,0%`) | 2/2 | 0/4 | 0/20 | `113,9 ms` |
| `bilingual-so400m-vlm` (có dấu) | `SigLIP2-SO400M-384` (1152d) + `Qwen2.5-VL-7B` | 20/20 | 19/20 | 18/20 (`90,0%`) | **14/20 (`70,0%`)** | 2/2 | 0/4 | 0/20 | `159,8 ms` |
| `bilingual-so400m-vlm` (không dấu) | `SigLIP2-SO400M-384` + `Qwen2.5-VL-7B` + `Claví` | 20/20 | 18/20 | 17/20 (`85,0%`) | 14/20 (`70,0%`) | 2/2 | 0/4 | 1/20 | `161,6 ms` |

### 2.2. Đối chứng cùng bộ nhúng tiếng Việt (`dangvantuan`) trên `Ext-VN-24` (24 video)

Bảng dưới giữ nguyên `dangvantuan/vietnamese-document-embedding` và trọng số `D1` từ `Ext-VN-12` để tách riêng tác động của bộ mã hóa ảnh và mô tả VLM:

| Cấu hình & tầng mô hình | Tập câu | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` thuần ảnh (`Base-224`) | 72 câu toàn phần | 49/60 | 23/60 (`38,3%`) | 10/60 (`16,7%`) | 4/60 | 0/12 | 12/12 | 0/60 | - |
| `A1` thuần ảnh (`SO400M-384`) | 72 câu toàn phần | **50/60** | **27/60 (`45,0%`)** | **12/60 (`20,0%`)** | 4/60 | 0/12 | 12/12 | 0/60 | - |
| `D1` (`Base-224`, `index/ext-vn-24`) | 36 câu ẩn (`EXT13–24`) | 29/30 | 28/30 | 27/30 (`90,0%`) | 19/30 (`63,3%`) | 6/6 | 0/6 | 0/30 | `126,3 ms` |
| `D1` (`SO400M-384` + `Qwen2.5-VL-7B`) | 36 câu ẩn (`EXT13–24`) | 29/30 | 27/30 | **27/30 (`90,0%`)** | 18/30 (`60,0%`) | 6/6 | 0/6 | 0/30 | `145,9 ms` |
| `D1` (`Base-224`, `index/ext-vn-24`) | 72 câu toàn phần | 59/60 | 58/60 | **57/60 (`95,0%`)** | **45/60 (`75,0%`)** | 12/12 | 0/12 | 0/60 | `130,7 ms` |
| `D1` (`SO400M-384` + `Qwen2.5-VL-7B`) | 72 câu toàn phần | 59/60 | 56/60 | 54/60 (`90,0%`) | 42/60 (`70,0%`) | 12/12 | 0/12 | 0/60 | `166,8 ms` |

Thử nghiệm kiểm chứng huấn luyện riêng bộ xếp hạng cặp trên 12 video `EXT01–EXT12` của tầng `SO400M-384 + Qwen2.5-VL-7B` (với `l2_reg` lần lượt là `0,5`, `1,5` và `3,0`) cho đúng cùng kết quả trên các tập độc lập (`27/30` trên 36 câu ẩn `Ext-VN-24`, `54/60` trên 72 câu và `18/20` trên `bilingual-24`, `0` báo nhầm). Vì vậy hệ thống giữ chung một tệp trọng số [`configs/reranker_d1.json`](../configs/reranker_d1.json) cho cả hai tầng chỉ mục.

## 3. Nhận xét và lựa chọn vận hành

Trên cấu hình thuần hình ảnh `A1`, `SigLIP2-SO400M-384` cải thiện rõ rệt so với `Base-224` (`R@5 ≥ 0,5` tăng từ `23/60` lên `27/60`, `R@1 ≥ 0,5` tăng từ `10/60` lên `12/60`). Câu truy vấn hình ảnh không có lời thoại `PUB55` (*"Nhìn qua kính chắn gió ô tô thấy người mặc áo xanh đi xe máy ngược chiều trên con ngõ"*, `EXT16`) vốn trượt trên `Base-224` nay đạt ngưỡng gắt `R@1 ≥ 0,7` (`[4,0s–12,0s]` so với nhãn `[4,5s–11,6s]`) nhờ đồng thuận giữa `SigLIP2-SO400M-384` (`image #1`) và mô tả `Qwen2.5-VL-7B` (*"Nhìn từ xe hơi, người đi xe đạp xuất hiện ở giữa đường, mặc áo xanh..."*, `CAPTION_SEM #3`).

Ở tính năng `Video ↔ Mô tả`, toàn bộ 30 video trong `bilingual-so400m-vlm` sử dụng trực tiếp 166 mô tả cảnh song ngữ đã lưu sẵn trong `index.db`, không cần khởi chạy lại VLM lúc mở web. Khi tìm ngược từ tóm tắt VLM về video gốc trên 14 video đại diện, hệ thống đạt `13/14` bằng tiếng Việt và `12/14` bằng tiếng Anh (hai ca nhầm rơi vào cặp video cùng chủ đề gần trùng nhau là chợ `EXT20 ↔ EXT11` và tàu ngầm `EXT22 ↔ EXT14`).

Ở chiều ngược lại, trên các truy vấn nhiều lời nói hoặc phụ đề (`D1` đa phương thức), tầng `Base-224` vẫn giữ ưu thế nhỏ về `R@1` tổng thể (`57/60` so với `54/60` trên `Ext-VN-24`, `19/20` so với `18/20` trên `bilingual-24`) và nhanh hơn khoảng `35–45 ms`. Giao diện web giữ cả hai tầng để người dùng chuyển trực tiếp trên thanh tiêu đề: `bilingual-so400m-vlm` làm mặc định cho mô tả VLM thực và tìm cảnh trực quan chi tiết, còn `bilingual-vi-en` và `ext-vn-24` phù hợp khi ưu tiên độ trễ thấp và ít VRAM. Các tệp bảng chấm chi tiết lưu trong [`benchmarks/bilingual_so400m_vlm/`](../benchmarks/bilingual_so400m_vlm/).
