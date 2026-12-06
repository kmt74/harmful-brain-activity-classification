# Kaggle HMS v7 — train toàn bộ rồi submission

1. Gắn dữ liệu competition HMS (train.csv, train_spectrograms) bằng tài khoản đã có quyền; notebook không tự chấp nhận rules. Không upload lại ZIP 19 GB vào working.
2. Dùng notebook đúng tên người/model; mặc định MODE='develop', bật GPU, Internet nếu tải ImageNet weights. Save Version và tải/giữ output khi xong.
3. Phiên mới Add Input output development, đặt MODE='full_train'. Tự lấy best_epoch, model được khởi tạo mới và học đủ 106.800 dòng. Không resume v6 hoặc warm-start dev weights vào full.
4. Phiên nộp: Add Input output full_train và competition; MODE='submit', Internet OFF. Chọn FULL_RUN_DIRS rõ ràng nếu có nhiều output. Notebook chỉ suy luận và tạo /kaggle/working/submission.csv. Save Version → Submit/Late Submission nếu tài khoản có quyền.
5. Test công khai một dòng chỉ là ví dụ. Khi chấm, code đọc test.csv mới để lấy đủ EEG IDs; không giữ cache dự đoán của public example hoặc cắt theo sample cũ.

Chi tiết: [giao thức v7](COMPETITION_V7.md), [tham khảo giải pháp mạnh](HMS_SOTA_REVIEW_V7.md). Cần timm cho backbone tương ứng. Có tùy chọn lưu wheel timm trong phiên train và dùng OFFLINE_WHEEL_DIR khi submit; torch/torchvision/dependencies phải khớp. Không huấn luyện trong phiên submit bị giới hạn thời gian.
