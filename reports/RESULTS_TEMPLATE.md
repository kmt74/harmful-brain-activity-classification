# Bảng kết quả để điền sau khi chạy dữ liệu thật

**Dữ liệu:** phiên bản ___; số bệnh nhân ___; số EEG ___; số đoạn ___; số đoạn dùng để train ___; seed 42. Fold 0 là test, fold 1 là validation.

| Mô hình | Tập đánh giá | Số bệnh nhân | Số đoạn | KL ↓ | Macro-F1 ↑ | Thời gian train |
|---|---|---:|---:|---:|---:|---:|
| Prior phiếu train | Validation | | | | | — |
| Baseline phổ tần | Validation | | | | | |
| CNN spectrogram | Validation | | | | | |
| Prior phiếu train | Test | | | | | — |
| Baseline phổ tần | Test | | | | | |
| CNN spectrogram | Test | | | | | |

Chỉ điền ba hàng test sau khi đã khóa cấu hình bằng validation. Ghi rõ nếu các mô hình dùng tập con khác nhau; khi đó không so sánh trực tiếp điểm số. Đính kèm confusion matrix sáu lớp, đường loss, và 2–3 ca phân tích lỗi có chú thích dữ liệu.
