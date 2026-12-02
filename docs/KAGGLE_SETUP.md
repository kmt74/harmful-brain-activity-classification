> Bản hiện hành là split v5: 85.410 train / 10.733 validation / 10.657 test. V5 phải train mới; xem [kế hoạch](NEXT_STEPS_V5.md). Notebook [02_tien_kaggle_inference.ipynb](../notebooks/02_tien_kaggle_inference.ipynb) tạo submission từ trọng số Small CNN v3/v4 đã hoàn tất.

# Dùng dữ liệu và split HMS chung trên Kaggle

Nguồn: [HMS trên Kaggle](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data).
Ngày chuẩn bị 30/11/2026. ZIP gốc `hms-harmful-brain-activity-classification.zip` trong Downloads có 19.762.787.900 byte;
giải nén 26.402.595.750 byte. Dữ liệu trên máy hiện tại ở `D:/Datasets/hms-harmful-brain-activity-classification`.
Không đưa EEG, spectrogram, ZIP hoặc token vào Git.

## Tham gia cuộc thi và thêm dữ liệu

1. Đăng nhập tài khoản của từng thành viên, mở [HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification).
2. Nếu chưa có quyền dữ liệu, vào **Rules** và chọn **Join Competition / I Understand and Accept** theo giao diện hiển thị.
   Mỗi người tự đọc/chấp nhận điều khoản bằng tài khoản của mình. Cuộc thi đã đóng nên tên/vị trí nút có thể khác.
3. Tạo notebook rồi chọn **Import Notebook / Upload Notebook**, tải `notebooks/00_shared_hms_pipeline.ipynb` lên.
4. Trong editor mở **Input → Add Input** (có giao diện ghi **Add Data**), tìm **HMS - Harmful Brain Activity Classification**
   trong Competitions và chọn **Add**. Kiểm tra `train.csv`, `train_spectrograms/` xuất hiện dưới `/kaggle/input`.
5. Nếu 403/thiếu quyền, kiểm tra tài khoản, rules và nguồn competition đã gắn. Không chép API token vào notebook.
6. Giữ `CREATE_SPLIT=False`. Notebook nhúng sẵn ID/fold chính thức, khôi phục vào `/kaggle/working/hms_shared_split_v3`
   và kiểm tra hash. Không cần upload dữ liệu hoặc tạo lại split.
7. Khi triển khai backbone, chọn **Settings / Session options → Accelerator → GPU** nếu còn quota; kiểm tra CUDA.
8. **Save Version → Save & Run All** để lưu output và bàn giao đúng phiên bản. Cuối notebook có đánh giá chuẩn dùng chung.

Theo [Kaggle Notebook documentation](https://www.kaggle.com/docs/notebooks), nguồn competition yêu cầu chấp nhận rules;
input được gắn vào notebook, output lưu ở `/kaggle/working`. Không giải nén 26,40 GB vào thư mục output Kaggle;
dùng nguồn competition trực tiếp. Trên máy cá nhân, chỉ giải nén một lần trên ổ còn đủ dung lượng.

## Chia tập chính thức

| Phần | Fold | Mẫu | Bệnh nhân | Tỷ lệ mẫu |
|---|---|---:|---:|---:|
| Train | 2–9 | 85.405 | 1.561 | 79,967% |
| Validation | 1 | 10.677 | 194 | 9,997% |
| Test nội bộ | 0 | 10.718 | 195 | 10,036% |
| Fit cuối | 1–9 | 96.082 | 1.755 | 89,964% |

Toàn bộ 106.800 mẫu và 1.950 bệnh nhân được sử dụng; không bỏ hàng để đạt tỷ lệ tròn.
CSV tham chiếu 17.089 EEG ID; ZIP có 17.300 file EEG, trong đó 211 file không có hàng tham chiếu trong `train.csv`.
Giữ nguyên các file đó, không tự thêm chúng vào train/test có nhãn. Các EEG được CSV tham chiếu đều có file.
Tỷ lệ gần 80/10/10 do không tách các đoạn của cùng bệnh nhân. Sáu lớp đều có trong cả ba phần.
Không dùng `test.csv` Kaggle để tự tính metric vì nó không có nhãn chuyên gia.

Giao thức `hms-shared-v3-balanced-test10` khởi tạo 10 fold bằng StratifiedGroupKFold không shuffle,
sau đó cân metadata bằng seed 42: số dòng, sáu consensus counts, tổng soft-target mass và số bệnh nhân.
Mỗi bước chỉ di chuyển/đổi chỗ nguyên bệnh nhân khi mục tiêu cố định cải thiện; không dùng tín hiệu hay điểm model.
Phép chia shuffle cũ có chênh phân phối nhãn mềm validation gần 8 điểm phần trăm nên được thay trước khi khóa.
Thuật toán/giới hạn bước/trọng số được ghi trong notebook và source, không dò seed theo test score.

Bundle chính thức: [artifacts/hms_shared_split_v3](../artifacts/hms_shared_split_v3).
SHA-256 của `train_folds.csv`:

```text
e07d3d907e5780b82e65096f855a94a9573b9aa2d6e9a6e56bce8a37ddf10fd5
```

Không dùng script chia 5 fold của scaffold cũ để tạo split mới. Không sửa seed, gán lại fold hoặc loại mẫu riêng từng model.
Nếu đổi dữ liệu hay preprocessing, thống nhất giao thức mới và chạy lại cả bảng. Test chỉ mở sau khi khóa cấu hình.

## Dữ liệu và audit

`train.csv` chứa ID, offset, consensus và số phiếu; `train_spectrograms/*.parquet` là đầu vào chung cho năm backbone.
`train_eegs/` giữ để phân tích EEG thô hoặc nghiên cứu mở rộng. Sáu cột theo thứ tự SZ, LPD, GPD, LRDA, GRDA, Other.
Soft target là số phiếu chia tổng phiếu; consensus dùng cho F1/confusion matrix, giữ nguyên kể cả khi hòa phiếu.
Đây là sáu mẫu hoạt động EEG, không phải sáu bệnh; Other không đồng nghĩa hoàn toàn bình thường.

Audit toàn bộ cửa sổ được tổng hợp trong `signal_quality_status.json` và `signal_quality_summary.csv` của bundle.
Bản chi tiết và các danh sách train/val/test/train_pool ở `D:/Datasets/hms-team-preparation`.
Không phải chạy lại full audit nếu metadata/split hash khớp audit chung; notebook vẫn smoke test các mẫu train.

## Chạy lại bước chuẩn bị

```powershell
python scripts/prepare_hms_data.py --data-root D:/Datasets/hms-harmful-brain-activity-classification --bundle-out artifacts/hms_shared_split_v3 --reports D:/Datasets/hms-team-preparation --archive C:/Users/minht/Downloads/hms-harmful-brain-activity-classification.zip --workers 4
python scripts/build_shared_notebook.py
```

Lệnh chỉ kiểm kê/chia/audit, không train backbone hay đánh giá test. Nếu bundle tồn tại, kiểm tra và tái sử dụng,
không ghi đè mapping đã khóa. Giữ ZIP gốc để đối chiếu nguồn.
