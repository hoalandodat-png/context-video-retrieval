# Đánh giá truy xuất video song ngữ trên `bilingual-vi-en`

## Kết quả chính

Giữ nguyên cấu hình [D1](../configs/D1.yaml) với [trọng số xếp hạng khóa từ Ext-VN-12](../configs/reranker_d1.json) trên kho 30 video song ngữ (24 tiếng Việt + 6 tiếng Anh). Trên 20 truy vấn có đáp án pha trộn 4 chiều ngôn ngữ (Anh→Anh, Việt→Anh, Anh→Việt, Việt→Việt) và 4 câu bẫy, hệ thống đạt **`19/20` (`95,0%`) `R@1 ≥ 0,5`**, **`20/20` (`100%`) `R@5 ≥ 0,5`**, **`20/20` (`100%`) `VR@5`**, **`2/2` `Order@1`**, **`0/4` báo nhầm** và **`0/20` từ chối nhầm** ở dạng câu gốc.

| Dạng nhập | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@5 ≥ 0,7 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [24 câu gốc](../benchmarks/bilingual_vi_en/full_24q_accented.md) | 20/20 | 20/20 | 19/20 (`95,0%`) | 15/20 | 14/20 (`70,0%`) | 2/2 | 0/4 | 0/20 | 113,9 ms |
| [24 câu bỏ dấu](../benchmarks/bilingual_vi_en/full_24q_unaccented.md) | 20/20 | 19/20 | 17/20 (`85,0%`) | 15/20 | 13/20 (`65,0%`) | 2/2 | 0/4 | 1/20 | 109,9 ms |

Độ trễ `p95` đo hàm tìm kiếm cục bộ trên NVIDIA GeForce RTX 2070 (8 GB VRAM), Python 3.12.14, 5 lượt làm nóng và 3 vòng xáo trộn (`72` lượt đo).

## Đối sánh 10 cấu hình `A1–D1` (24 câu gốc)

| Cấu hình | Thành phần chính | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A1` | Chỉ hình ảnh (`SigLIP 2`) | 18/20 | 9/20 | 5/20 | 3/20 | 0/2 | 4/4 | 0/20 |
| `A2` | Chỉ lời nói từ vựng (`FTS5`) | 13/20 | 11/20 | 2/20 | 1/20 | 0/2 | 4/4 | 0/20 |
| `A3` | Chỉ chữ trên hình (`VietOCR`) | 13/20 | 10/20 | 7/20 | 2/20 | 0/2 | 4/4 | 0/20 |
| `B1` | Hợp nhất RRF đều `1:1:1` | 16/20 | 12/20 | 5/20 | 2/20 | 0/2 | 4/4 | 0/20 |
| `C1` | RRF thích ứng + `multilingual-e5-base` + DP `O(k·T)` | 20/20 | 20/20 | 15/20 | 9/20 | 2/2 | 3/4 | 0/20 |
| `C2` | `C1` + tinh chỉnh biên `PySceneDetect` | 20/20 | 20/20 | 18/20 | 14/20 | 2/2 | 3/4 | 0/20 |
| `D1` | `C2` + cổng từ chối hai tầng + xếp hạng cặp | 20/20 | 20/20 | 19/20 | 14/20 | 2/2 | 0/4 | 0/20 |

## Dữ liệu và phân tích ca trượt

- [Danh mục video](../data/bilingual_vi_en.csv) gồm 24 video tiếng Việt (`EXT01–EXT24`) và 6 video tiếng Anh (`EN01–EN06`, xem [bảng nguồn](Nguon-video-Bilingual-VI-EN.md)), tổng 2.971 khung hình 1 fps, 723 cửa sổ, 728 cảnh `PySceneDetect`, 416 đoạn lời nói (`PhoWhisper-small` + `faster-whisper-small`) và 3.130 dòng chữ `VietOCR`.
- Nhánh ngữ nghĩa lời thoại dùng `intfloat/multilingual-e5-base` (MIT, 768 chiều) để khớp trực tiếp Việt→Anh và Anh→Việt trong cùng không gian vector.
- **Ca trượt duy nhất ở bản gốc (`BIL09`, Việt → `EN05`):** Truy vấn mô tả phát biểu kéo dài 14 giây (`21,0–35,0s`) bị `Silero-VAD` tách thành hai đoạn thoại rời nhau. Hạng đầu trả đúng video `EN05` tại đoạn sau (`25,7–32,0s`, `tIoU = 0,448`); đoạn rộng hơn nằm ở hạng 2 (`tIoU = 0,618`).
- **Hai ca trượt thêm khi bỏ dấu (`BIL07`, `BIL10`):** Khi bỏ dấu các câu tiếng Việt dịch sang tiếng Anh (`"ba muoi... chin muoi sau"`), độ tương đồng ngữ nghĩa giảm nhẹ dưới ngưỡng sàn hoặc lệch một cửa sổ kế cận (`tIoU@5 = 0,800` ở `BIL10`).

Xem chi tiết từng câu tại [D1_accented.csv](../benchmarks/bilingual_vi_en/D1_accented.csv) và [D1_unaccented.csv](../benchmarks/bilingual_vi_en/D1_unaccented.csv).

## Chạy lại

```powershell
.\scripts\stop_web.ps1
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m sir.check --index index/bilingual-vi-en
.\.venv\Scripts\python.exe scripts/run_experiments.py --mode ext-ablation `
  --index index/bilingual-vi-en --labels labels/bilingual_vi_en_eval.jsonl `
  --out-dir runs/bilingual_vi_en/full_24q_accented
.\.venv\Scripts\python.exe scripts/run_experiments.py --mode ext-ablation `
  --index index/bilingual-vi-en --labels labels/bilingual_vi_en_eval.jsonl `
  --no-diacritics --out-dir runs/bilingual_vi_en/full_24q_unaccented
```
