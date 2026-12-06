# Kiểm tra notebook HMS v7 — 06/12/2026

Đã tạo mẫu 00, năm notebook theo phân công gốc và một bản EfficientNet-B2 thử thêm cho Tiến. Chưa train model v7; chưa xác nhận điểm, thời gian GPU, tải ImageNet weights hay inference từ trọng số thật. Nhóm sẽ chạy các phần đó trên Kaggle.

## Phạm vi đã kiểm tra

- **41 kiểm thử qua**, bỏ chọn một kiểm thử có train mạng. Kiểm tra chia nhóm, nhãn mềm/hybrid loss, tiền xử lý, ghép dự đoán theo ID và schema submission.
- **7/7 notebook** chạy hết chế độ check trên dữ liệu thật; mỗi notebook đọc 32 cửa sổ train/validation. Đã chặn hàm khởi tạo mọi torch.nn.Module và optimizer để bảo đảm không chạy backbone. Notebook bàn giao không chứa output hay kết quả giả.
- Development **96.067 / 10.733 dòng**, **1.755 / 195 bệnh nhân**; kiểm tra không trùng patient_id/eeg_id/spectrogram_id giữa train và validation. Cả hai phần đủ sáu lớp. Chênh lệch tỉ lệ nhãn cứng lớn nhất train–val **0.326 điểm phần trăm**; trung bình nhãn mềm **0.354 điểm phần trăm**. Đây là độ gần về nhãn, không chứng minh phân bố tín hiệu giống nhau hoặc bảo đảm không overfit.
- Full loader lấy **đủ 106.800 dòng / 1.950 bệnh nhân**, không validation, không drop_last. Test nội bộ cũ không bị bỏ lại; fold 0 nay thuộc development train, và full fit lấy tất cả fold.
- Kiểm thử phần mềm submit dùng logits cố định, test.csv giả có ba EEG ID và sample_submission chỉ một ID: giữ đủ ba ID, không yêu cầu pretrained, xác suất và hash hợp lệ. Đây không phải inference thực nghiệm trên HMS.
- Code notebook được biên dịch, kiểm schema; runtime chung giống nhau. Link B2 cũ giống byte với notebook 06. Ba notebook v6-hybrid được lưu nguyên byte từ commit trước; mapping v5/v6 không đổi.

## Việc phải chạy trên Kaggle

1. develop: bật GPU, validation mỗi epoch, early stopping theo KL; giữ đánh giá, predictions_val.csv, best.pt/last.pt và log. Kiểm lại dự đoán khi reload.
2. full_train: gắn output develop; dùng best_epoch, khởi tạo mới rồi học toàn bộ dữ liệu có nhãn. Giữ final.pt, last.pt, log và full_fit_summary.json. Không báo điểm val cũ của model full như held-out.
3. submit: gắn full output, Internet OFF; suy luận test.csv hiện tại và xuất submission.csv. Test công khai một dòng không cho điểm kiểm định; nhãn test ẩn không có trong notebook.

Bằng chứng chi tiết và SHA256 từng notebook ở [validation.json](validation.json). [Quy trình](../../docs/COMPETITION_V7.md), [nguồn tham khảo và giới hạn SOTA](../../docs/HMS_SOTA_REVIEW_V7.md).
