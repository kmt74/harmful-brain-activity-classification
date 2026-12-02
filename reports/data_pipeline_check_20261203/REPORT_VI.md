# Kiểm tra dữ liệu và pipeline, không train model — 03/12/2026

Đã chạy `scripts/check_data_pipeline.py` thành công trên toàn bộ metadata 106.800 mẫu HMS, mapping v5 đã khóa và cache 48 đặc trưng tín hiệu/hash của toàn bộ 106.800 cửa sổ. Đọc lại trực tiếp 64 cửa sổ train/validation để kiểm tra Dataset. Không tạo model, không tạo optimizer, không backward, không chạy backbone hay đánh giá dự đoán trên test.

Lượt chẩn đoán có train được chuẩn bị trước đó đã dừng khi người dùng làm rõ yêu cầu. Log chỉ có giai đoạn chọn/nạp dữ liệu; chưa bắt đầu bước train. Script chẩn đoán có train và tài liệu/test đi kèm do agent vừa tạo đã được gỡ, thay bằng script chỉ kiểm tra.

## Kết quả kiểm tra thực tế

| Phép kiểm tra | Kết quả |
|---|---|
| Số mẫu train / validation / test v5 | 85.410 / 10.733 / 10.657 |
| Trùng label/patient/EEG/spectrogram giữa các cặp tập | 0, cả 12 phép kiểm tra |
| Trùng hash tensor thô đã mask và tensor chuẩn hóa qua tập | 0 nhóm hash ở cả hai loại |
| Checksum metadata, mapping và cache đặc trưng | Khớp |
| Ràng buộc metadata từng cặp | 63/63 đạt ngưỡng thiết kế |
| Chênh tỷ lệ nhãn cứng lớn nhất giữa hai tập | 0,6306 điểm phần trăm |
| Chênh trung bình nhãn mềm lớn nhất giữa hai tập | 0,5386 điểm phần trăm |
| Đọc lại tensor thật / đối chiếu hash và nhãn theo label_id | 64/64 khớp |
| KL trong code so với công thức tính độc lập, dùng logits cố định | Sai số tuyệt đối 4,83 × 10⁻⁸ |

Toàn bộ 48 đặc trưng cache đều hữu hạn. Cache được tạo từ lần quét toàn bộ dữ liệu trước đó; lần này xác minh checksum và đối chiếu cửa sổ đọc lại, không quét lại tất cả file tín hiệu thô. Hash trùng bằng 0 không chứng minh không tồn tại mẫu gần trùng hoặc lỗi danh tính chưa biết.

## Điểm chưa thể khẳng định

2.016 phép đối chiếu đặc trưng tín hiệu gồm 48 đặc trưng × 7 nhóm (toàn bộ và sáu lớp) × 3 cặp tập × 2 đơn vị (đoạn và trung vị bệnh nhân): trung vị |SMD| = 0,1098; lớn nhất 0,7155; 537 phép có |SMD| > 0,2. Đây là các so sánh có phụ thuộc nhau, không phải 2.016 thí nghiệm độc lập. Mốc 0,2 chỉ để mô tả độ lệch, không phải kiểm định đạt/trượt đã được chứng minh cho HMS.

Như vậy metadata được cân trong sai số đã đặt, nhưng **đặc trưng tín hiệu vẫn còn lệch**. Không thể ghi nhận yêu cầu “train, validation, test có phân phối giống hệt nhau” là đã được chứng minh. Các chỉ số này cũng chưa xác định mức chênh lệch nào gây ra đường loss cụ thể.

## Đọc code và đối chiếu log đã gửi

- Dataset lấy nhãn theo đúng dòng `label_id` và chuẩn hóa sáu cột phiếu thành phân bố. 64 mẫu đọc lại được đối chiếu trực tiếp với số phiếu metadata; tên `Seizure` và `SZ` được ánh xạ chung trong `consensus_indices`.
- Chuẩn hóa spectrogram theo từng cửa sổ/kênh; không fit mean/std từ toàn bộ train/validation/test.
- DataLoader development chỉ fit folds 2–9, validation fold 1. Fold 0 không nằm trong loader train/validation.
- Validation gọi `model.eval()` và `torch.no_grad()`. Dự đoán được ghép bằng `label_id`, có kiểm tra thiếu/trùng ID. Chưa thấy lỗi hiển nhiên ở các đường code đã kiểm tra; chưa chạy forward model để xác minh hành vi thực thi.
- `train_kl` là trung bình loss online qua các batch khi trọng số đang thay đổi; `val_kl` đo sau epoch. Chúng không phải hai phép đánh giá cùng checkpoint, dù cùng định nghĩa KL.
- Log người dùng gửi ghi **v3**, checksum `e07d3d907e5780b82e65096f855a94a9573b9aa2d6e9a6e56bce8a37ddf10fd5`, không phải v5. Validation KL các epoch 1–5 lần lượt 1,04352; 0,97007; **0,92558**; 0,93112; 1,02757. Validation có giảm đến epoch 3 rồi mới tăng, không tăng suốt từ đầu. Không dùng log v3 để khẳng định kết quả huấn luyện của v5.

Kết luận giới hạn: chưa thấy lỗi ghép nhãn/loss hoặc rò rỉ ID/exact-window trong phạm vi kiểm tra; vẫn có chênh lệch tín hiệu. Chỉ kiểm tra dữ liệu/code không đủ kết luận nguyên nhân duy nhất của validation KL tăng là split hay overfitting. Không đổi split theo điểm validation, không có kết quả model mới được tạo trong lần kiểm tra này.

## Chạy lại kiểm tra

Từ thư mục repository, trong môi trường đã cài dependencies:

```powershell
python scripts/check_data_pipeline.py --data-root D:\Datasets\hms-harmful-brain-activity-classification --feature-cache runs/split_distribution_check_20261203/window_features.parquet --output runs/data_check_new
```

Chọn thư mục output mới để giữ nguyên bằng chứng cũ. Nếu chưa có cache, script `scripts/extract_split_diagnostics.py` chỉ đọc dữ liệu, tính đặc trưng/hash; không train model:

```powershell
python scripts/extract_split_diagnostics.py --data-root D:\Datasets\hms-harmful-brain-activity-classification --output runs/input_audit --workers 4
```

Sau đó truyền `runs/input_audit/window_features.parquet` vào `--feature-cache`. Kết quả máy đọc nằm trong `summary.json`, bảng nhãn, overlap, 63 tiêu chí, SMD và các ID cửa sổ đọc lại cùng thư mục báo cáo này.
