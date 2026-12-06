# Tiến — notebook v7 train/validation/full-data/submission

Theo phân công chính, dùng [01_tien_small_cnn.ipynb](../notebooks/01_tien_small_cnn.ipynb). Bản thử thêm [06_tien_efficientnet_b2.ipynb](../notebooks/06_tien_efficientnet_b2.ipynb); link 03_tien_efficientnet_b2.ipynb cũ trỏ tới cùng nội dung B2 v7.

- MODE='develop': train 96.067 mẫu, val 10.733 mẫu, bệnh nhân không giao nhau; early stopping patience 4 bằng KL validation, tối đa 15 epoch. Giữ best.pt, last.pt và ZIP output.
- MODE='full_train': Add Input output develop, tự lấy best_epoch từ config; train model mới trên **toàn bộ 106.800 mẫu**. Không còn validation độc lập trong phase này, không early stop trên tập model đang học.
- MODE='submit': Add Input output full_train, tắt Internet; chỉ load final.pt, tạo /kaggle/working/submission.csv theo test.csv mới. Không dùng notebook inference Small CNN v6 bốn kênh cho model v7 tám kênh.
- MODE='check': chỉ kiểm dữ liệu; không tạo model hoặc optimizer. Chưa tạo kết quả train khi chỉ chạy check.

Small CNN không có ImageNet pretrained. B2 và các backbone timm mặc định có pretrained trong phiên train; phiên submit luôn pretrained=False rồi nạp checkpoint đầy đủ, không tải weights. [Giao thức chung](COMPETITION_V7.md) và [cách gắn dữ liệu/output](KAGGLE_SETUP.md) có mô tả resume, wheel offline, log, ZIP và ensemble.

Không resume checkpoint cũ sang v7. Log tách train_objective và train_kl; validation/early stopping bằng val_kl. Giữ kết quả development để phân tích lỗi, số đo full fit để chứng minh đủ dữ liệu, và điểm Kaggle sau khi nền tảng chấm. Không có nhãn test ẩn trong notebook.
