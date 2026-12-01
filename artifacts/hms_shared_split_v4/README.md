# Split v4 dùng chung cho năm model

Tạo ngày 01/12/2026 từ cùng 106.800 nhãn/1.950 bệnh nhân của HMS. V3 giữ nguyên ở thư mục bên cạnh.

| Phần | Fold | Số đoạn | Bệnh nhân |
|---|---|---:|---:|
| Train | 2–9 | 85.440 | 1.560 |
| Validation | 1 | 10.680 | 195 |
| Test nội bộ | 0 | 10.680 | 195 |

SHA-256 mapping: `e5ab44e0c0a932da6853a6705fd2a3c726588f9f173ad8465ad6f20152c081e1`.

MILP tìm nghiệm khả thi theo metadata: 10% số đoạn/bệnh nhân ở mỗi holdout; hard counts, soft mass và strata số phiếu/đồng thuận trong ±5% tương đối quanh lượng mục tiêu; số bệnh nhân mỗi lớp trong ±20%; top-1 bệnh nhân chiếm tối đa 35% số đoạn mỗi lớp. Seed 42 hoán vị thứ tự bệnh nhân, ngân sách solver 60 giây. Version SciPy/sklearn và cấu hình nằm trong manifest. Fold 2–9 được gán bằng SGKF8 bên trong train để tương thích loader.

`patient_coverage_audit.csv` báo số bệnh nhân, top-1/top-3 và số bệnh nhân hiệu dụng theo trọng số đoạn. GPD test v4 có 26 bệnh nhân, top-1 32,4%; validation có 18, top-1 28,5%. Không xem số đoạn như các quan sát độc lập. Bệnh nhân có quá nhiều đoạn của một lớp để đạt trần holdout được giữ ở train; cần nêu giới hạn chọn mẫu này và kiểm tra độ nhạy qua CV khi có tài nguyên. Đây không phải bảo đảm mọi phân phối tín hiệu giống hệt nhau hoặc validation loss giảm.

`signal_quality_status.json` ghi rõ tái sử dụng bản audit từng cửa sổ v3 đã xác minh SHA-256, rồi ghép lại theo split v4. Source cache đủ 106.800 label ID duy nhất, 0 lỗi; raw metadata khớp hash, preprocessing giữ nguyên, các file tham chiếu tồn tại và không có mtime mới hơn source audit. Việc kiểm tra mtime dựa trên dữ liệu cục bộ không bị thay đổi âm thầm; nếu dữ liệu đã được sửa/chép nguồn khác, chạy lại full audit. Không tuyên bố đã đọc lại toàn bộ tín hiệu trong bước tổng hợp v4. Nguồn hash, duration và certificate được lưu để truy vết.

Mapping/metadata/checkpoint v3 không tương thích với nội bộ v4. Mọi model v4 khởi tạo mới vì test v4 có bệnh nhân từng nằm trong train v3. Cả năm dùng mapping nhúng trong notebook hiện hành; giữ CREATE_SPLIT=False. Không chọn lại mapping bằng điểm model/Kaggle. Test model chưa được đánh giá.
