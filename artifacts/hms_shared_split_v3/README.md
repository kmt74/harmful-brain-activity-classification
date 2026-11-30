# Split chính thức dùng chung cho năm mô hình

Chuẩn bị ngày 30/11/2026 từ ZIP HMS do nhóm tải. Tất cả 106.800 `label_id` trong `train.csv` có một fold,
không có patient/EEG/spectrogram ID xuất hiện ở nhiều fold. Không chứa EEG, spectrogram hoặc số phiếu từng mẫu.

| Phần | Fold | Mẫu | Bệnh nhân |
|---|---|---:|---:|
| Train | 2–9 | 85.405 | 1.561 |
| Validation | 1 | 10.677 | 194 |
| Test | 0 | 10.718 | 195 |

Test có 10,036% số đoạn do giữ nguyên nhóm bệnh nhân; không bỏ đoạn để làm tròn.
Fit cuối trên folds 1–9 sau khi chốt cấu hình từ validation, sau đó mới đánh giá test một đợt.

- `train_folds.csv`: chỉ `label_id,fold`; ghép 1:1 với metadata gốc.
- `split_manifest.json`: metadata/protocol/fold hash, thuật toán, thứ tự lớp, phiên bản thư viện tạo split.
- `split_audit.csv`: phân bố consensus, soft target, số phiếu, bệnh nhân mỗi lớp theo split.
- `metadata_audit.json`: số ID, phân bố nhãn/phiếu/đồng thuận và số đoạn mỗi bệnh nhân.
- `signal_quality_status.json`, `signal_quality_summary.csv`: kết quả audit mọi cửa sổ spectrogram.
- `data_provenance.json`: thông tin ZIP gốc, metadata hash, số file/ID; không chứa đường dẫn/token riêng tư.

SHA-256 mapping: `e07d3d907e5780b82e65096f855a94a9573b9aa2d6e9a6e56bce8a37ddf10fd5`.

Bản đồ này được nén/nhúng trực tiếp trong notebook chung. Người chạy chỉ cần gắn competition HMS,
giữ `CREATE_SPLIT=False`, không tải một split khác hay tự chia lại. Bản v1/v2 không tương thích.

Khởi tạo bằng SGKF 10 fold không shuffle, rồi cân đối metadata bằng di chuyển/đổi chỗ nguyên bệnh nhân,
seed 42 và số bước cố định, đối xứng cả 10 fold. Không train model, không đọc tín hiệu hoặc dùng điểm test
để chọn split. Có dùng nhãn cho stratification giống nguyên tắc chia phân tầng thông thường.
