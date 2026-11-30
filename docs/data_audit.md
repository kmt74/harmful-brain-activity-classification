# Kiểm kê dữ liệu HMS ngày 30 tháng 11 năm 2026

Đã kiểm kê từ ZIP HMS do nhóm tải, không dùng số liệu tổng hợp. Giao thức chính thức là v3;
notebook nhúng bản đồ ID/fold và checksum, giữ CREATE_SPLIT=False. Chưa huấn luyện năm backbone hoặc đánh giá model trên test.

| Mục | Kết quả đo |
|---|---:|
| Dòng metadata | 106.800 |
| Bệnh nhân | 1.950 |
| EEG ID được metadata tham chiếu | 17.089 |
| File EEG trong ZIP | 17.300 |
| EEG thiếu trong số được tham chiếu | 0 |
| EEG không được train.csv tham chiếu | 211 |
| Spectrogram ID và file | 11.138 |
| Ô metadata thiếu | 0 |
| label_id trùng | 0 |
| Hàng trùng spectrogram và offset | 0 |
| Số phiếu mỗi mẫu min / median / max | 1 / 3 / 28 |
| Số đoạn mỗi bệnh nhân min / median / max | 1 / 19 / 2.215 |
| Cửa sổ spectrogram đã audit | 106.800 |
| Lỗi cấu trúc cửa sổ | 0 |
| Cửa sổ có kênh phổ hoàn toàn rỗng hoặc hằng | 0 |

Giữ nguyên 211 file EEG ngoài metadata, không đưa chúng vào tập có nhãn hoặc coi là test có ground truth.
Audit này kiểm tra toàn bộ spectrogram dùng chung; chưa phải audit dạng sóng EEG thô toàn tập.

## Split và phân phối

| Phần | Mẫu | Bệnh nhân | Tỷ lệ mẫu | Sai lệch consensus lớn nhất | Sai lệch soft target lớn nhất |
|---|---:|---:|---:|---:|---:|
| Train | 85.405 | 1.561 | 79,967% | 0,380 điểm phần trăm | 0,114 điểm phần trăm |
| Validation | 10.677 | 194 | 9,997% | 0,602 điểm phần trăm | 0,619 điểm phần trăm |
| Test | 10.718 | 195 | 10,036% | 3,096 điểm phần trăm | 1,317 điểm phần trăm |

So sánh tỷ lệ từng lớp với toàn bộ metadata. Cả ba phần đều đủ sáu lớp và không giao nhau về patient/eeg/spectrogram ID.
Không tuyên bố phân phối giống hệt nhau; patient groups không được chia nhỏ. Chỉ dùng metadata để stratify,
không dùng model hay test score để chọn split. Mẫu train cuối là folds 1–9, gồm 96.082 mẫu/1.755 bệnh nhân.

## Chất lượng phổ

Tỷ lệ ô không hợp lệ trung bình theo cửa sổ: train 1,811%, validation 2,424%, test 1,367%.
Không có kênh toàn lỗi/hằng; vẫn có cửa sổ thiếu trên 90% số ô. Xem missingness_audit.csv để biết số lượng,
không âm thầm loại mẫu riêng cho từng model. Pipeline mask → log1p → clip q995 → Z-score theo kênh/cửa sổ → fill 0.
Mức thiếu tối đa 98,667% ở train, 97,333% ở validation, 95,667% ở test.

## Bằng chứng và phần cần làm tiếp

Bằng chứng trong [bundle chính thức](../artifacts/hms_shared_split_v3): metadata_audit.json,
split_audit.csv, signal_quality_status.json, signal_quality_summary.csv, missingness_audit.csv và data_provenance.json.
Bản per-window audit ở D:/Datasets/hms-team-preparation/signal_quality.csv; hash được ghi trong audit status.
Hướng dẫn [join competition và Add Input](KAGGLE_SETUP.md). Không đưa dữ liệu thô vào Git.

Tiếp theo: mỗi người triển khai backbone, chạy forward/backward và overfit ít mẫu train để bắt lỗi, rồi train chung cấu hình.
Đánh giá validation và test ở cuối notebook theo cùng schema; chưa có KL/F1 của năm backbone để báo cáo.
