# Thử nghiệm tách riêng giấy phép (`experiments/`)

Thư mục này chứa các phép thử so sánh dùng mô hình có giấy phép copyleft, tách biệt khỏi gói chính `sir/`:
1. **Dịch máy Việt -> Anh trên nhánh ảnh:** `VinAIResearch/VinAI_Translate` (`vinai-translate-vi2en-v2`, `GNU AGPL-3.0`).
2. **Mô hình Ảnh–Văn bản tiếng Việt:** `minhnguyent546/ViCLIP-OT` (yêu cầu `torch>=2.8.0`, `GNU GPL-3.0`).

Chạy trong môi trường ảo riêng (`experiments/.venv-exp`) để giữ phần mã `sir/` chỉ phụ thuộc các giấy phép `Apache-2.0`, `MIT` và `BSD-3-Clause`.
