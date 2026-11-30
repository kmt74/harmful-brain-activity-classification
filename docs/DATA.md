# Dữ liệu HMS

> **Hướng dẫn hiện hành:** [Join competition, Add Input và dùng split v3](KAGGLE_SETUP.md).
> Dữ liệu thật đã giải nén ở ổ D; split 85.405 train / 10.677 validation / 10.718 test được nhúng trong notebook.
> Giữ `CREATE_SPLIT=False`. Các lệnh chia 5 fold bên dưới là scaffold lịch sử, không tạo split chính thức mới từ chúng.

Nguồn chính: [Kaggle – HMS Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data). Cuộc thi đã đóng; bài tập dùng dữ liệu train công bố để tự đánh giá nội bộ.

## File cần dùng

| File/thư mục | Vai trò |
|---|---|
| `train.csv` | Metadata từng đoạn: `patient_id`, `eeg_id`, `label_id`, offset, nhãn consensus, số phiếu cho 6 lớp. |
| `train_eegs/` | EEG thô dạng Parquet, dùng cho phân tích tín hiệu và baseline đặc trưng. |
| `train_spectrograms/` | Phổ tần do cuộc thi cung cấp, dùng làm đầu vào CNN. |

Tải qua tab **Data** trên Kaggle sau khi đáp ứng điều kiện truy cập hiển thị ở đó. Không cần tải test ẩn để làm bài tập. Đặt file dưới `data/raw/` theo đúng cấu trúc tải được; thư mục này bị Git bỏ qua. Nếu không đủ dung lượng, tải và chạy trực tiếp trong Kaggle Notebook rồi chỉ đưa code/kết quả tổng hợp lên repo.

## Sáu nhãn

| Cột | Ký hiệu | Ý nghĩa |
|---|---|---|
| `seizure_vote` | SZ | Cơn động kinh trên EEG |
| `lpd_vote` | LPD | Phóng điện định kỳ khu trú một bên |
| `gpd_vote` | GPD | Phóng điện định kỳ lan tỏa |
| `lrda_vote` | LRDA | Hoạt động delta có nhịp khu trú một bên |
| `grda_vote` | GRDA | Hoạt động delta có nhịp lan tỏa |
| `other_vote` | Other | Mẫu khác |

Các cột `*_vote` là **số phiếu**, không phải sáu nhãn bệnh đồng thời. Chuẩn hóa bằng cách chia mỗi số phiếu cho tổng phiếu của dòng để thu mục tiêu xác suất sáu lớp. `expert_consensus` là nhãn cứng phục vụ phân tích bổ sung.

## Kiểm kê và chia dữ liệu

```powershell
.venv\Scripts\python.exe scripts/audit_metadata.py --csv data/raw/train.csv --out data/processed/audit.json
.venv\Scripts\python.exe scripts/make_folds.py --csv data/raw/train.csv --out data/processed/train_folds.csv --seed 42
.venv\Scripts\python.exe scripts/extract_features.py --csv data/raw/train.csv --eeg-dir data/raw/train_eegs --out data/processed/eeg_features.parquet
```

Một người có thể có nhiều `eeg_id` và một EEG có thể chứa nhiều đoạn/offset. Vì vậy **chia fold theo `patient_id` trước khi chuẩn hóa đặc trưng hoặc chọn mô hình**. Fold 0 dành cho test, fold 1 cho validation, fold 2–4 cho train. Giữ nguyên các fold cho cả baseline và CNN. Kiểm tra số người/lớp ở mỗi fold; nếu lớp quá ít hoặc vắng trong một fold, ghi nhận và điều chỉnh giao thức trước khi huấn luyện.

`extract_features.py` đọc cửa sổ EEG 50 giây tại `eeg_label_offset_seconds`, lấy công suất các dải delta/theta/alpha/beta/gamma ở toàn cửa sổ và 10 giây giữa. Script loại kênh EKG, điền giá trị thiếu bằng trung vị của **chính cửa sổ**, rồi xuất một hàng cho mỗi `label_id`. Không dùng `patient_id` hay nhãn làm đặc trưng. Với dữ liệu đầy đủ, bước này phải đọc nhiều file Parquet nên có thể mất thời gian; dùng `--max-rows` để kiểm tra trước.

## Lưu ý tái lập

- Ghi lại phiên bản dữ liệu Kaggle và ngày tải vào `docs/data_audit.md`.
- Kiểm tra offset trước khi trích 50 giây EEG và vị trí 10 giây trung tâm được gán nhãn.
- Các đoạn cùng bệnh nhân hoặc EEG không được rơi vào nhiều fold.
- Không tính một hàng/đoạn là một bệnh nhân độc lập khi báo cáo số mẫu.
- Không tải lại dữ liệu vào GitHub hay chia sẻ file thô ngoài điều kiện của Kaggle.
