# Việc cần làm tiếp theo của nhóm

1. Lưu output lần chạy v3 đang có: để early stopping hoàn tất và tải ZIP. Dùng notebook trong `notebooks/archive/` để đọc/resume v3 đúng giao thức.
2. Tiến import lại `01_tien_small_cnn.ipynb` bản v4, Add Input HMS, bật GPU, Run All. V4 dùng thư mục và RUN_TAG mới, train từ khởi tạo ngẫu nhiên. Bốn người còn lại lấy `00_shared_hms_pipeline.ipynb` cùng bản v4 và chỉ triển khai backbone đã phân công.
3. Giữ nguyên preprocessing, KL, AdamW, batch, seed, epoch/patience. Chọn checkpoint bằng validation. Bàn giao ZIP chứa logs, trọng số và metric có nhãn; không trộn metric/split/checkpoint v3 với v4.
4. Sau khi cả năm cấu hình đã khóa, thực hiện final fit folds 1–9 theo số epoch chọn từ validation, rồi mở test nội bộ một đợt để tổng hợp KL/F1/confusion matrix. Chỉ sau đó mới chọn có train lại toàn bộ 100% cho mục đích Kaggle hay không; notebook hiện hỗ trợ development và final 90%, chưa có stage train 100%.
5. Muốn lấy thêm điểm Kaggle, import `02_tien_kaggle_inference.ipynb`, Add Input HMS và output model đã train xong; chạy để tạo submission.csv rồi Submit/Late Submission. Notebook inference hỗ trợ Small CNN v3/v4 có preprocessing tương thích; điểm của phiên bản nào phải ghi đúng phiên bản đó. Các model khác cần factory riêng tương ứng.

## Split v4 thay đổi gì

V3 kiểm tra ID độc lập nhưng test GPD có 2.008 đoạn từ ba bệnh nhân, 1.988 đoạn từ một người. V4 bổ sung cân bệnh nhân từng lớp, số phiếu/đồng thuận và trần đóng góp của một bệnh nhân. Phân phối được chọn bằng metadata; chưa có model nào được dùng để chọn mapping v4.

V4 có 85.440 train / 10.680 validation / 10.680 test; tương ứng 1.560 / 195 / 195 bệnh nhân. Cả năm dùng mapping/checksum nhúng sẵn. Bảng `patient_coverage_audit.csv` báo cả số bệnh nhân, top-1/top-3 và số bệnh nhân hiệu dụng theo trọng số đoạn để không nhầm số đoạn với số quan sát độc lập.

Các ràng buộc ±5% là **sai số tương đối quanh lượng mục tiêu 10%**, không phải cho phép lệch 5 điểm phần trăm tỷ lệ lớp. Số bệnh nhân mỗi lớp có sai số tương đối ±20%; trần top-1 là 35%. Đây là lựa chọn thiết kế của nhóm, không phải ngưỡng chuẩn phổ quát hoặc bảo đảm model học tốt.

Bệnh nhân có quá nhiều đoạn của một lớp để đáp ứng trần holdout phải ở train. Vì vậy holdout được phân tầng có chủ đích và chưa đại diện mọi độ dài bản ghi/bệnh nhân. Phân tích cần nêu giới hạn này; nếu đủ GPU, kiểm tra độ nhạy bằng nhiều fold theo bệnh nhân trong pool 90% phát triển và báo biến thiên. Không chọn lại split dựa trên điểm model hoặc Kaggle.

Đổi mapping làm thay đổi bệnh nhân test. Trọng số v3 đã học một phần bệnh nhân của test v4; v4 phải train mới, không resume v3. Model vẫn có thể overfit trên v4; xử lý bằng checkpoint tốt nhất/early stopping và báo trung thực đường loss.

## Kết quả để nộp bài lớn

Phân tích từng lớp và lỗi lấy từ validation/test nội bộ có nhãn. Điểm Kaggle là kết quả bổ sung trên test ẩn, không có nhãn trả về để tính F1 hoặc confusion matrix. Lưu `submission.csv`, `submission_info.json`, URL/version notebook, checkpoint SHA và điểm chấm thực tế. Nút Late Submission và quyền tài khoản cần được kiểm tra khi nộp; bản notebook chỉ tạo file, không tự gửi bài hoặc tự điền điểm.
