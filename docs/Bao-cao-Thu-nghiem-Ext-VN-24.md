# Đánh giá truy xuất video tiếng Việt trên Ext-VN-24

## Kết quả chính

Giữ nguyên [D1](../configs/D1.yaml) với [trọng số huấn luyện trên 12 video đầu](../configs/reranker_d1.json). Trên 30 truy vấn có đáp án thuộc 12 video bổ sung, hệ thống trả về đúng đoạn ở hạng đầu cho **25 câu có dấu (83,3%)** và **22 câu không dấu (73,3%)**. Cả hai lượt đều từ chối đúng 6 câu bẫy, đồng thời bỏ sót 1 câu có đáp án.

| Bộ câu | Dạng nhập | VR@5 | R@5 ≥ 0,5 | R@1 ≥ 0,5 | R@1 ≥ 0,7 | Order@1 | Báo nhầm | Từ chối nhầm | p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [36 câu](../benchmarks/ext_vn24/unseen_36q_accented.md) | Có dấu | 29/30 | 26/30 | 25/30 | 18/30 | 4/6 | 0/6 | 1/30 | 130,5 ms |
| [36 câu](../benchmarks/ext_vn24/unseen_36q_unaccented.md) | Không dấu | 29/30 | 25/30 | 22/30 | 15/30 | 4/6 | 0/6 | 1/30 | 171,7 ms |
| [72 câu](../benchmarks/ext_vn24/full_72q_accented.md) | Có dấu | 59/60 | 56/60 | 55/60 | 44/60 | 10/12 | 0/12 | 1/60 | 127,5 ms |
| [72 câu](../benchmarks/ext_vn24/full_72q_unaccented.md) | Không dấu | 59/60 | 55/60 | 52/60 | 42/60 | 10/12 | 0/12 | 1/60 | 161,6 ms |

R@1 và R@5 xét đoạn đúng video và đủ tỉ lệ giao trên hợp theo thời gian (tIoU). VR@5 kiểm tra mã video trước cổng từ chối. Order@1 kiểm tra thêm mốc của từng sự kiện. Các số đếm truy xuất dùng mẫu số là số câu có đáp án. Độ trễ p95 đo hàm tìm kiếm cục bộ trên RTX 2070, Python 3.12.14, sau 5 lượt làm nóng và 3 lượt xáo trộn mỗi câu. Thời gian tải mô hình và tải video nằm ngoài phép đo.

## Dữ liệu và cách tách

- [Danh mục](../data/ext_vn24.csv) gồm 24 video từ Wikimedia Commons, tổng thời lượng 42 phút 21,675 giây. [Bảng nguồn](Nguon-video-Ext-VN-24.md) ghi tác giả và thông tin quyền sử dụng.
- [Chỉ mục](../index/ext-vn-24/manifest.json) có 2.541 ảnh ở 1 fps, 620 cửa sổ, 612 cảnh, 338 đoạn lời nói có từ hợp lệ và 2.360 bản ghi chữ trên hình. Dòng chỉ có dấu chấm ở EXT13 được loại trước khi tạo vector. Có 29 khoảng OCR được cắt về mốc kết thúc video.
- [PUB37–PUB72](../labels/ext_vn24_unseen_eval.jsonl) gồm 9 câu OCR, 9 câu lời nói, 6 câu hình ảnh, 6 câu thứ tự, 4 câu đảo thứ tự và 2 câu sai số. Mỗi lượt tìm trên đủ 24 video. Điểm zero-shot ở đây chỉ việc giữ nguyên trọng số từ Ext-VN-12 khi chấm các video mới.
- [Bộ 72 câu](../labels/ext_vn24_eval.jsonl) ghép thêm PUB01–PUB36 đã dùng trong phát triển. Bản không dấu được tạo từ cùng câu gốc. Hai lượt nhập không phải hai mẫu độc lập.
- Các nhãn mới được soạn với sự hỗ trợ của ảnh trích mỗi giây, ASR và OCR. Việc tham khảo chính dữ liệu nhận dạng có thể ưu tiên câu khớp từ khóa. Mốc thời gian chưa được gán lại mù bởi người thứ hai. Một số video có cùng địa điểm hoặc cùng tác phẩm. Kết quả chỉ dùng cho phát triển, tách biệt với tập Test tự quay V01–V30.

## Phân tích truy vấn mới

| Loại | Số câu có đáp án | R@1 có dấu ≥ 0,5 | R@1 không dấu ≥ 0,5 |
|---|---:|---:|---:|
| Chữ trên hình | 9 | 9 | 8 |
| Lời nói | 9 | 8 | 7 |
| Hình ảnh | 6 | 4 | 3 |
| Thứ tự | 6 | 4 | 4 |

- **PUB48 và PUB55** đều chọn nhầm EXT11. Ở PUB55, đoạn đúng của EXT16 vẫn nằm trong 5 kết quả đầu.
- **PUB58** trả đúng video chợ Hội An nhưng lấy cảnh ở giây 94,733–102,733. Người bán đeo găng xanh xuất hiện ở giây 68,5–73,2.
- **PUB62** bị từ chối với lý do `excluded_by_ordering` dù trên hình có tàu 186 và sau đó là tàu 187. Cần kiểm tra các mốc ứng viên OCR dùng cho từng vế.
- **PUB65** có hai mốc dự đoán ở giây 48 và 52. Đoạn bao dự đoán là 46,767–56 giây, so với nhãn 45,1–52,1 giây. tIoU đạt 0,4893, thấp hơn ngưỡng 0,5.
- **PUB37, PUB47 và PUB59** chỉ trượt khi bỏ dấu. Ở PUB37, hệ thống khôi phục “Đà Nẵng” thành “đã nâng”. Ở PUB59, “kiệu có rèm” trở thành “kiệu cỏ rèm”. Đây là các sai khác quan sát được, chưa tách riêng ảnh hưởng nhân quả của từng bước.

Đối chiếu kết quả từng câu trong hai bảng [có dấu](../benchmarks/ext_vn24/D1_accented.csv) và [không dấu](../benchmarks/ext_vn24/D1_unaccented.csv). Các cột thời gian dùng mili giây và khoảng nửa mở `[start_ms, end_ms)`.

## Kiểm định chéo bộ xếp hạng

Sau khi lưu bốn lượt chấm, chạy [LOVO-CV 24 lượt](../benchmarks/ext_vn24/reranker_cv_report.json) với 48 câu đơn sự kiện, mỗi câu có hai dạng nhập. Kết quả ngoài mẫu trên tập ứng viên đạt **87/96** ở tIoU ≥ 0,5 và **66/96** ở tIoU ≥ 0,7. Trọng số ban đầu tương ứng đạt **87/96** và **66/96**.

Mỗi lượt loại khỏi huấn luyện các câu có đáp án trong video giữ lại. Một câu khớp nhiều video được chấm đúng một lần theo mã đích nhỏ nhất. Toàn bộ video vẫn tham gia truy xuất ứng viên. Bộ xếp hạng nhận trực tiếp 10 đặc trưng từ hàm tìm kiếm, dùng tối đa 20 ứng viên và tắt cổng từ chối trong bước kiểm định. Câu thứ tự và câu âm chỉ tham gia phép đo trên bộ đầy đủ.

[Trọng số khớp trên toàn bộ 24 video](../benchmarks/ext_vn24/reranker_d1_ext_vn24.json) được lưu riêng. Nhóm `end_to_end` trong báo cáo huấn luyện đánh giá lại chính bộ câu đã dùng để khớp trọng số. Web và các bảng ở đầu trang vẫn dùng trọng số Ext-VN-12.

## Chạy lại

Dừng máy chủ trước khi đo độ trễ. Chạy từ thư mục gốc với môi trường đã cài các gói ML và mô hình khôi phục dấu.

```powershell
$python = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $python -m sir.check --index index/ext-vn-24
foreach ($set in 'unseen_36q', 'full_72q') {
    $labels = if ($set -eq 'unseen_36q') { 'labels/ext_vn24_unseen_eval.jsonl' } else { 'labels/ext_vn24_eval.jsonl' }
    & $python scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-24 --labels $labels --out-dir "runs/ext_vn24/${set}_accented"
    & $python scripts/run_experiments.py --mode ext-ablation --index index/ext-vn-24 --labels $labels --no-diacritics --out-dir "runs/ext_vn24/${set}_unaccented"
}
& $python scripts/train_reranker.py --index index/ext-vn-24 --labels labels/ext_vn24_eval.jsonl --out-weights runs/ext_vn24/reranker_d1_ext_vn24.json --out-report runs/ext_vn24/reranker_cv_report.json
```

Các tệp dự đoán chi tiết và mẫu đo độ trễ được ghi trong `runs/ext_vn24/`. Thư mục [benchmarks/ext_vn24](../benchmarks/ext_vn24/) lưu các bảng tổng hợp, mã băm, dự đoán D1 rút gọn và báo cáo kiểm định chéo.

Các tệp JSON tổng hợp giữ mã băm tại thời điểm đo trên Windows. Trường `git_lf_sha256` bổ sung mã băm của hai tệp JSON sau khi Git chuẩn hóa xuống dòng từ CRLF sang LF. Giá trị của các trường trong hai tệp giữ nguyên.
