# Tiến chạy Small CNN trên Kaggle

Dùng [01_tien_small_cnn.ipynb](../notebooks/01_tien_small_cnn.ipynb). Notebook độc lập, đã có model và train loop; không cần clone repo hoặc cài timm.

1. Tải file notebook về, mở Kaggle và chọn Import Notebook / Upload Notebook.
2. Add Input competition **HMS – Harmful Brain Activity Classification**. Cần thấy `train.csv` và `train_spectrograms/`. Nếu chưa có quyền, làm theo [hướng dẫn dữ liệu](KAGGLE_SETUP.md), chấp nhận rules bằng tài khoản của mình. Không upload ZIP 19 GB.
3. Chọn GPU trong Settings / Session options. Giữ mặc định `RUN_TRAIN=True`, `DEMO_MODE=False`, `CREATE_SPLIT=False`, `RUN_FINAL=False`, `UNLOCK_TEST=False`.
4. Save Version và chạy toàn bộ cell. Notebook tự khôi phục mapping chung, kiểm tra dữ liệu, chạy thử forward/backward rồi train tối đa 15 epoch; early stopping patience 4 theo KL validation.
5. Khi hoàn tất, tải `/kaggle/working/tien_small_cnn/tien_small_cnn_outputs.zip` trong Output. Gửi ZIP và URL/version notebook cho nhóm.

Model gồm ba khối Conv 16/32/64 + GroupNorm + ReLU + MaxPool, global average pooling và Linear 6 logits: **24.230 tham số**, khởi tạo ngẫu nhiên. Dùng cùng split, preprocessing, KL loss và AdamW với các thành viên khác. Train 85.405 mẫu, validation 10.677, test 10.718; tách theo bệnh nhân. Chưa có điểm HMS được điền sẵn.

Cell cuối xuất `results_summary.csv`, `TIEN_RUN_REPORT.md`, KL, macro-F1, balanced accuracy, metric từng lớp, confusion matrix và learning curve. ZIP kèm cấu hình, code model, `best.pt`, `last.pt`, history và validation predictions. Đây là đánh giá validation; test vẫn khóa đến khi nhóm chốt cả năm model.

## Tiếp tục khi phiên Kaggle bị ngắt

Sau mỗi epoch hoàn tất, notebook lưu `last.pt` gồm model, optimizer và trạng thái ngẫu nhiên. Nếu ngắt giữa epoch, epoch đó sẽ chạy lại từ checkpoint trước. Cần lưu được output của phiên trước; nếu chưa hoàn tất epoch đầu thì chưa có checkpoint để tiếp tục.

Trong phiên mới, Add Input output của phiên cũ. Đặt `RESTORE_RUN_DIR = Path("/kaggle/input/<output-cu>/.../small_cnn_seed42_v1_development")`, trỏ đúng thư mục có `last.pt`, giữ nguyên cấu hình rồi Run All. Checkpoint được sao chép sang thư mục working và đối chiếu model/seed/protocol/checksum trước khi chạy tiếp. Khi cùng run đã hoàn tất, notebook nạp lại checkpoint tốt nhất và xuất báo cáo. Muốn chạy lại từ đầu, đổi `RUN_TAG`, chẳng hạn `"v2"`; giữ toàn bộ run để báo cáo, không chọn run bằng điểm test.

## Trạng thái kiểm chứng

Đã kiểm tra forward/loss/backward với batch HMS thật trên CPU và kiểm tra luồng train/đánh giá/đóng gói bằng fixture tổng hợp. Bộ kiểm thử gồm kiểm tra resume cho trọng số, history và dự đoán khớp chính xác với chạy liền mạch. Chưa train đầy đủ HMS trên GPU; kết quả thực nghiệm sẽ được tạo khi Tiến chạy notebook trên Kaggle. Không sử dụng số liệu fixture tổng hợp trong báo cáo môn học.
