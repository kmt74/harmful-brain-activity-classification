# Kiểm tra chế độ Run All — 06/12/2026

Bổ sung MODE="all" và hướng dẫn thao tác đầy đủ. Giữ nguyên recipe khoa học v7, mapping bệnh nhân, loss và năm model; chỉ gộp development → fresh full fit → public preview để giảm thao tác. Mỗi stage vẫn giữ checkpoint/log riêng.

- **44 kiểm thử qua**, một kiểm thử train mạng được bỏ chọn. Sau khi bổ sung kiểm tra đóng gói/đánh giá cuối, chạy lại module v7: **10/10 qua**.
- **7/7 notebook** chạy hết MODE check trên dữ liệu thật; mỗi notebook đọc 32 cửa sổ. Có chặn khởi tạo nn.Module/optimizer. Mẫu 00 mặc định check; sáu notebook thành viên/thử thêm mặc định all. Link B2 cũ giống byte bản 06.
- Kiểm thử phần mềm all dùng callback và đối tượng Python đơn thuần: development chạy trước, epoch chọn từ development được dùng cho full, hai lần khởi tạo riêng, full lấy mọi dòng và không val. Kiểm cả có/không public test. Không tạo mạng, optimizer, nạp trọng số hay train thật.
- Chạy cell cuối trên fixture phần mềm: lấy bảng/hình từ thư mục development, tạo ZIP hợp lệ chứa submit_ready.ipynb. Không xuất đánh giá held-out từ model full.
- Notebook submit_ready sinh sẵn được kiểm schema/biên dịch. Đã chạy runtime, workflow và cell cuối bằng logits cố định; chặn train/khởi tạo mạng/optimizer, giữ đủ ba EEG ID khi sample_submission chỉ một ID. Đây không phải inference thực nghiệm HMS.
- Hướng dẫn có chọn file theo người, Add Input, cấu hình GPU/Internet, Save Version, giữ output, nộp inference, timm offline, tách phiên/resume và bàn giao kết quả.

**Chưa train model v7 tại máy điều phối**, chưa đo chất lượng, thời gian/quota GPU hoặc kiểm tải ImageNet weights trên Kaggle. Một phiên all vẫn cần tài nguyên cho hai lượt train; không bảo đảm đủ mọi phiên. Phiên nộp dùng submit_ready.ipynb, chỉ suy luận test ẩn, Internet OFF; public preview không thay cho điểm Kaggle.

[Bằng chứng và hash notebook](validation.json), [hướng dẫn đầy đủ](../../docs/KAGGLE_SETUP.md).
