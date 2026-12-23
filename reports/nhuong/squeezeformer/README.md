# Nhương · CNN–Squeezeformer · HMS đợt 2

Kết quả của `10_nhuong_cnn_squeezeformer.ipynb`, bắt đầu ngày 23/12/2026. Chế độ `develop` chạy trên CPU với seed 42, batch size 16, tối đa 15 epoch. Chọn epoch có KL kiểm định thấp nhất và dừng sớm sau 4 epoch liên tiếp không cải thiện.

| Số epoch đã chạy | Epoch được chọn | KL kiểm định | Macro F1 | Accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 3 | 1.004703 | 0.4988 | 51.95% |

Mỗi cửa sổ EEG dài 50 giây, lấy theo offset của từng dòng. Nhãn mô tả 10 giây ở giữa. Mô hình dùng 16 kênh lưỡng cực và 4 khối attention–convolution, dựa trên ý tưởng từ [CNN–Squeezeformer](https://github.com/darraghdog/kaggle-hms-3rd-place-solution).

Theo giao thức đợt 2, fold 1 là tập kiểm định (10.733 dòng, 195 bệnh nhân). Chín fold còn lại, gồm cả fold 0, là tập huấn luyện (96.067 dòng, 1.755 bệnh nhân). KL tính trên phân bố phiếu. Macro F1 và accuracy dùng nhãn đồng thuận. Các chỉ số này phục vụ chọn mô hình, không phải điểm test ẩn của [Kaggle HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification).

[Notebook tổng hợp](../../../notebooks/10_nhuong_cnn_squeezeformer.results.ipynb) đọc các bảng trong thư mục này. Chạy từ gốc repo hoặc thư mục notebooks với pandas, matplotlib và Jupyter. Xem [lịch sử huấn luyện](history.csv), [điểm theo lớp](per_class.csv), [cấu hình](recipe.json) và [môi trường](environment.json).

![Ma trận nhầm lẫn trên tập kiểm định](confusion_matrix.png)
