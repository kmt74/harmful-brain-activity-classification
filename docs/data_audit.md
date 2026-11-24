# Kiểm kê dữ liệu HMS

Điền từ dữ liệu Kaggle thật trước khi huấn luyện. Không chép file EEG thô vào tài liệu.

| Mục | Giá trị cần điền |
|---|---|
| Phiên bản dữ liệu và ngày tải | Chưa chạy |
| Số hàng `train.csv` | Chưa chạy |
| Số `patient_id` | Chưa chạy |
| Số `eeg_id` | Chưa chạy |
| Số `spectrogram_id` | Chưa chạy |
| Số phiếu mỗi đoạn: min/median/max | Chưa chạy |
| Số đoạn có phiếu chia cho nhiều lớp | Chưa chạy |
| Số file EEG đọc lỗi/thiếu | Chưa chạy |
| Số hàng dùng để trích đặc trưng | Chưa chạy |

## Phân bố fold theo bệnh nhân

Chạy `scripts/make_folds.py`, sau đó điền bảng. Kiểm tra mỗi `patient_id` chỉ xuất hiện ở một fold.

| Fold | Vai trò | Số bệnh nhân | Số EEG | Số đoạn | SZ | LPD | GPD | LRDA | GRDA | Other |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Test | | | | | | | | | |
| 1 | Validation | | | | | | | | | |
| 2–4 | Train | | | | | | | | | |

## Bất thường và quyết định

- Ghi các offset không hợp lệ, kênh thiếu, NaN, file lỗi và cách xử lý.
- Nếu dùng tập con, ghi **quy tắc chọn trước khi xem kết quả** và số bệnh nhân còn lại ở từng lớp.
- Ghi lệnh chạy, thời gian trích đặc trưng và dung lượng file đầu ra.
