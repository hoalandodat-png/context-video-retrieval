# Báo cáo nâng tầng mô hình: `SigLIP2-SO400M-384` + `Qwen2.5-VL-7B-Instruct` (4-bit)

Tài liệu này ghi nhận kết quả đánh giá đối xứng giữa tầng chuẩn nhẹ (`SigLIP2-Base-224`, 768 chiều) và tầng nâng cấp (`SigLIP2-SO400M-384`, 1.152 chiều, kết hợp 166 mô tả cảnh song ngữ sinh trực tiếp bởi `Qwen2.5-VL-7B-Instruct` lượng tử hóa 4-bit NF4) trên cùng kho 30 video (`EXT01–EXT24` + `EN01–EN06`) và cấu hình `D1` giữ nguyên trọng số từ `Ext-VN-12`.

## 1. Cấu hình phần cứng và quá trình dựng chỉ mục

- **Phần cứng đo:** Windows 11, Python 3.12.14, NVIDIA GeForce RTX 2070 (8 GB VRAM, kiến trúc Turing `sm_75`).
- **Kịch bản dựng:** [`scripts/build_so400m_vlm_index.py`](../scripts/build_so400m_vlm_index.py) chạy cô lập VRAM theo 3 pha độc lập để phù hợp GPU 8 GB:
  1. **Sinh mô tả cảnh bằng VLM thật (`unsloth/Qwen2.5-VL-7B-Instruct-bnb-4bit`, Apache 2.0):** Nạp toàn bộ trọng số lên `cuda:0` (`6.609 MiB` VRAM, chuyển `compute_dtype` của 196 lớp `Linear4bit` sang `float16` cho Tensor Core RTX 2070, tốc độ sinh ~`10,1 tok/s`). Đọc dải ảnh ghép contact sheet 4 khung hình/cảnh kèm ngữ cảnh ASR/OCR để sinh `166` mô tả song ngữ (`caption_vi || caption_en`) cho đủ 30 video trong `1.012,1 giây` (~16,9 phút), sau đó giải phóng toàn bộ VRAM.
  2. **Mã hóa khung hình độ phân giải cao (`google/siglip2-so400m-patch14-384`, Apache 2.0, FP16):** Mã hóa 2.971 khung hình 1 fps sang ma trận `vectors.f32.npy` kích thước `(2971, 1152)` (`13,69 MB`).
  3. **Nhúng ngữ nghĩa và đóng gói nguyên tử:** Nhúng song song 416 đoạn `ASR` và 166 mô tả `CAPTION` bằng `intfloat/multilingual-e5-base` (`582 × 768`), ghi nguyên tử vào [`index/bilingual-so400m-vlm/`](../index/bilingual-so400m-vlm/) (`17,5 MB` tổng dung lượng) và kiểm chứng `SHA-256`.
- **An toàn chống ảo giác trên cổng `D1`:** Các bản ghi `CAPTION` / `CAPTION_SEM` được tách hoàn toàn khỏi phân phối cosine của `ASR_SEM`, không cập nhật độ phủ từ vựng cốt lõi (`best_lexical_cov`), không dùng để nới biên cảnh, và bị loại trừ tuyệt đối khỏi cổng xác minh mã số `missing_number_token`. Đồng thời với truy vấn chuỗi đa mệnh đề (`k >= 2`), vùng đệm `halo ±4s` được tắt để tránh bằng chứng ở vế sau rò ngược sang cửa sổ vế trước.

## 2. Đối sánh trực tiếp `Base-224` vs `SO400M-384 + Qwen2.5-VL-7B`

### 2.1. Kho song ngữ 30 video (`labels/bilingual_vi_en_eval.jsonl`, 24 truy vấn)

| Chỉ mục (`D1`) | Bộ mã hóa ảnh & VLM | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm | `p95` | VRAM phục vụ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bilingual-vi-en` | `SigLIP2-Base-224` (768d) | 20/20 | 19/20 | **19/20 (`95,0%`)** | 14/20 (`70,0%`) | 2/2 | 0/4 | 0/20 | `113,9 ms` | ~`1,7 GB` |
| `bilingual-so400m-vlm` (có dấu) | `SigLIP2-SO400M-384` (1152d) + `Qwen2.5-VL-7B` | 20/20 | 19/20 | 18/20 (`90,0%`) | **14/20 (`70,0%`)** | 2/2 | 0/4 | 0/20 | `159,8 ms` | ~`2,9 GB` |
| `bilingual-so400m-vlm` (không dấu) | `SigLIP2-SO400M-384` + `Qwen2.5-VL-7B` + `Claví` | 20/20 | 18/20 | 17/20 (`85,0%`) | 14/20 (`70,0%`) | 2/2 | 0/4 | 1/20 | `161,6 ms` | ~`2,9 GB` |

### 2.2. Đối chứng cùng bộ nhúng tiếng Việt (`dangvantuan`) trên `Ext-VN-24` (24 video)

Để so sánh công bằng tầng hình ảnh và mô tả VLM mà không lẫn yếu tố đổi bộ nhúng chữ, bảng dưới giữ nguyên `dangvantuan/vietnamese-document-embedding` và trọng số `D1` khóa từ `Ext-VN-12`:

| Cấu hình & tầng mô hình | Tập câu | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm | `p95` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A1` thuần ảnh — `Base-224` | 72 câu toàn phần | 49/60 | 23/60 (`38,3%`) | 10/60 (`16,7%`) | 4/60 | 0/12 | 12/12 | 0/60 | - |
| `A1` thuần ảnh — `SO400M-384` | 72 câu toàn phần | **50/60** | **27/60 (`45,0%`)** | **12/60 (`20,0%`)** | 4/60 | 0/12 | 12/12 | 0/60 | - |
| `D1` — `Base-224` (`index/ext-vn-24`) | 36 câu ẩn (`EXT13–24`) | 29/30 | 28/30 | 27/30 (`90,0%`) | 19/30 (`63,3%`) | 6/6 | 0/6 | 0/30 | `126,3 ms` |
| `D1` — `SO400M-384 + Qwen2.5-VL-7B` | 36 câu ẩn (`EXT13–24`) | 29/30 | 27/30 | **27/30 (`90,0%`)** | 18/30 (`60,0%`) | 6/6 | 0/6 | 0/30 | `145,9 ms` |
| `D1` — `Base-224` (`index/ext-vn-24`) | 72 câu toàn phần | 59/60 | 58/60 | **57/60 (`95,0%`)** | **45/60 (`75,0%`)** | 12/12 | 0/12 | 0/60 | `130,7 ms` |
| `D1` — `SO400M-384 + Qwen2.5-VL-7B` | 72 câu toàn phần | 59/60 | 56/60 | 54/60 (`90,0%`) | 42/60 (`70,0%`) | 12/12 | 0/12 | 0/60 | `166,8 ms` |

## 3. Phân tích những gì nâng tầng giải quyết được và đánh đổi thực tế

1. **Đột phá trên nhánh hình ảnh thuần và video câm không thoại (`PUB55`):**
   - Trên cấu hình chỉ hình ảnh `A1`, `SigLIP2-SO400M-384` vượt `Base-224` rõ rệt (`R@5 ≥ 0,5` tăng từ `23/60` lên `27/60`, `+6,7 điểm %`; `R@1 ≥ 0,5` tăng từ `10/60` lên `12/60`).
   - Câu khó nhất không có lời thoại hay chữ trên hình là `PUB55` (*"Nhìn qua kính chắn gió ô tô thấy người mặc áo xanh đi xe máy ngược chiều trên con ngõ"*, `EXT16` — trượt hoàn toàn trên `Base-224`) đã chuyển sang **trúng ở ngưỡng gắt `R@1 ≥ 0,7`** (`[4,0s–12,0s]` so với nhãn `[4,5s–11,6s]`) nhờ đồng thuận giữa `SigLIP2-SO400M-384` (`image #1`) và mô tả VLM thật của `Qwen2.5-VL-7B` (*"Nhìn từ xe hơi, người đi xe đạp xuất hiện ở giữa đường, mặc áo xanh..."*, `CAPTION_SEM #3`).
2. **Mô tả cảnh song ngữ thực tế cho chức năng `Video ↔ Mô tả`:**
   - Thay cho mẫu ghép trích rút thủ công, toàn bộ 30 video trong `bilingual-so400m-vlm` đều có mô tả cảnh song ngữ sinh trực tiếp từ `Qwen2.5-VL-7B` (lưu ngay trong bảng `evidence` của `index.db` nên hoạt động tức thì trên mọi máy sao chép kho mã mà không cần nạp lại VLM).
   - Ví dụ mẫu thực tế sinh từ `Qwen2.5-VL-7B`:
     - `EXT12`: *"Hai nhân vật mặc đồng phục màu xanh dương ngồi trên máy bay..."*
     - `EXT16`: *"Nhìn từ xe hơi, người đi xe đạp xuất hiện ở giữa đường, mặc áo xanh, không đội mũ bảo hiểm."*
     - `EXT22`: *"Nhân viên mặc áo xanh trong một môi trường tàu ngầm, đang nói chuyện..."*
     - `EXT23`: *"Những người mặc áo dài và nón lá đang di chuyển trên xe tải trong một thị trấn..."*
   - Khi dán ngược tóm tắt VLM vào truy vấn `Mô tả → Video`, hệ thống đạt `13/14` tiếng Việt và `12/14` tiếng Anh (2 ca nhầm duy nhất rơi vào cặp video cùng chủ đề gần trùng nhau là chợ `EXT20 ↔ EXT11` và tàu ngầm `EXT22 ↔ EXT14`).
3. **Đánh đổi trung thực (Biên Pareto cho báo cáo):**
   - Trên câu hỏi thiên lời nói và chữ (`D1` đa phương thức), bộ xếp hạng cặp `configs/reranker_d1.json` vốn được khớp trên phân phối cosine của `Base-224` nên `Base-224` vẫn nhỉnh hơn ở độ chính xác tổng thể (`57/60` vs `54/60` trên `Ext-VN-24`, `19/20` vs `18/20` trên `bilingual-24`) và nhanh hơn ~`35–45 ms` (`~1,7 GB` vs `~2,9 GB` VRAM).
   - Cả hai tầng chỉ mục đều được giữ song song trên giao diện web: `bilingual-so400m-vlm` làm mặc định cho trải nghiệm mô tả VLM thực và tìm cảnh trực quan chi tiết; `bilingual-vi-en` và `ext-vn-24` (`Base-224`) chọn được ngay ở thanh đầu trang cho nhu cầu tối ưu tốc độ và tài nguyên GPU thấp.
   - Các tệp đối chứng chính thức lưu tại [`benchmarks/bilingual_so400m_vlm/`](../benchmarks/bilingual_so400m_vlm/).
