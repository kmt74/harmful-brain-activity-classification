# Tiến — chạy notebook HMS v7

Theo phân công chính, dùng [01_tien_small_cnn.ipynb](../notebooks/01_tien_small_cnn.ipynb). Bản [06 EfficientNet-B2](../notebooks/06_tien_efficientnet_b2.ipynb) chỉ để thử thêm; cả hai mặc định khởi tạo ngẫu nhiên để cùng chế độ với nhóm. Small CNN không cần timm.

Import bản dễ đọc 07/12/2026: **62 cell, khoảng 344 KB**, vẫn dưới giới hạn Kaggle 1 MB. Luồng/cấu hình giữ nguyên; mapping phục hồi có cùng checksum. Khi lỗi, tải notebook.log/notebook_status.json/environment.json cùng run.log và last.pt nếu có; pipeline_contract.json dùng đối chiếu recipe/runtime/split giữa thành viên.

**Cách tiện nhất đã có trong file mới:** giữ MODE="all", gắn HMS, bật GPU rồi Save Version / Run All. Notebook tự chạy development (96.067 train / 10.733 val, early stopping KL patience 4), lấy best_epoch rồi khởi tạo model mới và học đủ 106.800 dòng. Sau đó xuất thử public submission, tạo submit_ready.ipynb, hiển thị đánh giá development và đóng ZIP output. Cần đủ thời gian/quota cho hai lần train.

Để nộp: import **submit_ready.ipynb** từ output thành notebook mới, gắn output train + competition HMS, GPU ON, Internet OFF, giữ MODE="submit". Save Version / Run All rồi Submit/Late Submission nếu tài khoản có quyền. Phiên này không train lại. CSV public một dòng không phải điểm test ẩn.

Nếu cần chia phiên, dùng MODE="develop" rồi MODE="full_train", gắn output develop cho full. Resume dùng đúng checkpoint stage; MODE all có RESTORE_DEVELOPMENT_RUN_DIR và RESTORE_FULL_RUN_DIR riêng. Không resume v6 hoặc dùng dev weights warm-start cho full.

Xem [hướng dẫn đầy đủ từng thao tác](KAGGLE_SETUP.md) để gắn dữ liệu/output, đặt đường dẫn, sửa lỗi, lưu wheel offline và bàn giao. Giữ ZIP, URL version, best.pt/last.pt/final.pt và predictions_val.csv. Chưa có kết quả model v7 cho tới khi chạy trên Kaggle.
