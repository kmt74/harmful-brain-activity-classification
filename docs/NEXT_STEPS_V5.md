> **Tài liệu lịch sử v5.** Bản hiện hành là [v6 90/5/5](PROTOCOL_V6.md), phát hành theo yêu cầu mới ngày 05/12/2026.

# Split v5 và cách kiểm chứng yêu cầu chung phân phối

V5 hiện hành được kiểm chứng ngày 03/12/2026 trên dữ liệu HMS đã tải. Xem [báo cáo số liệu và thí nghiệm](../reports/split_distribution_20261203/REPORT_VI.md) và [bảng nghiệm thu từng cặp](../artifacts/hms_shared_split_v5/pairwise_design_acceptance.csv).

1. Giữ nguyên output v3/v4 với notebook archive tương ứng. V5 đổi bệnh nhân giữa các tập, vì vậy phải khởi tạo và train lại từ đầu; không resume checkpoint v3/v4 lên v5.
2. Tiến dùng `01_tien_small_cnn.ipynb`, bốn thành viên dùng `00_shared_hms_pipeline.ipynb` cùng bản v5. Giữ CREATE_SPLIT=False, cùng mapping checksum, preprocessing, KL, optimizer và ngân sách train; chỉ khác backbone.
3. Train có 85.410 đoạn/1.560 bệnh nhân, validation 10.733/195, test 10.657/195. Test chiếm 9,978%, gần mục tiêu 10%; ưu tiên nguyên bệnh nhân và cân phân phối hơn làm tròn số đoạn tuyệt đối.
4. Notebook xuất bảng hard/soft label, số bệnh nhân/tập trung trọng số từng lớp và 63 phép đối chiếu metadata giữa train–val, train–test, val–test. Sai ngưỡng thì dừng; không chỉ kiểm tra đủ sáu lớp hoặc tỷ lệ 80/10/10.
5. Validation chọn checkpoint. Sau khi cả năm cấu hình khóa, final fit 90% theo epoch đã chốt rồi mở test nội bộ một đợt. Muốn kiểm tra độ nhạy, chạy thêm nhiều fold theo bệnh nhân trong pool phát triển 90%; không chọn lại split theo điểm model.

## Đã cân những gì

- Hard-label distribution, soft-label mean và tỷ lệ số phiếu/đồng thuận; kiểm tra thêm chất lượng nhãn **trong từng lớp**, không chỉ histogram toàn cục.
- Nhóm bệnh nhân theo số đoạn 1–8, 9–19, 20–47, 48–100, 101–250, >250; số bệnh nhân từng lớp, top-1 và chỉ số tập trung N hiệu dụng.
- Độc lập patient_id/eeg_id/spectrogram_id; exact hashes của đầu vào trên toàn bộ 106.800 cửa sổ. Hash khác nhau không loại trừ bản sao gần giống hoặc lỗi danh tính chưa biết.
- 48 đặc trưng tín hiệu, theo đoạn và trung vị bệnh nhân, toàn tập và trong từng lớp. Những chênh lệch còn tồn tại vẫn được báo, không bị xóa khỏi kết luận.

## Giới hạn của yêu cầu chung phân phối

Không thể chứng minh hai phân phối P(X,Y) giống hệt nhau từ hữu hạn dữ liệu. Ép các tensor/đoạn giống nhau ở ba tập sẽ mâu thuẫn với kiểm tra bệnh nhân mới và có thể gây leak. V5 bảo đảm các ràng buộc metadata và sai số đã khai báo trên mapping này; không bảo đảm mọi đặc trưng chưa đo hoặc mọi bệnh viện/thiết bị đều tương đương.

Ngưỡng nghiệm thu là hard/soft marginal ≤1,1 điểm phần trăm từng cặp, mean agreement ≤1 điểm, strata annotation trong từng lớp ≤4 điểm, conditional soft targets ≤5 điểm. Số thực tế xem CSV, nhiều mục đạt chặt hơn ngưỡng. Các ngưỡng là thiết kế của nhóm, không phải chuẩn thống kê phổ quát.

Để ưu tiên các phân phối trên, các ràng buộc phụ về số bệnh nhân/lớp và strata độ dài được nới từ thử nghiệm ±20% lên ±40% và ±25% tương đối quanh lượng mục tiêu (floor/ceil cho strata nhỏ), trong khi vẫn giữ trần top-1 35% và N hiệu dụng lớp holdout ít nhất 10. Không nới ngưỡng nghiệm thu từng cặp để phù hợp điểm model. Bộ giải và patient-swap chỉ nhìn metadata; không chấm model trên test khi tìm mapping. Những lần chưa tìm được nghiệm chỉ là giới hạn tính toán, không chứng minh ràng buộc bất khả thi.

Bệnh nhân quá lớn để đạt trần tập trung lớp bị giữ ở train. Holdout này là mẫu phân tầng có chủ đích, chưa đại diện hết mọi độ dài bản ghi cực lớn. N hiệu dụng theo trọng số đoạn chỉ mô tả mức tập trung, không phải số quan sát độc lập đã được chứng minh.

Hai đầu chẩn đoán phân biệt miền và hai đầu học nhãn đơn giản được báo đầy đủ trên train/validation; không dùng kết quả đó để lựa chọn split hoặc thay kết quả năm backbone. CI resample theo bệnh nhân. AUC gần 0,5 hoặc p-value không có ý nghĩa thống kê không chứng minh cùng phân phối. Loss validation vẫn có thể tăng do overfitting hoặc yếu tố chưa đo; dùng early stopping và checkpoint tốt nhất.

Điểm Kaggle là kết quả bổ sung trên test ẩn. Notebook inference hiện hành nạp Small CNN v3/v4/v5 có preprocessing tương thích; điểm của phiên bản nào phải ghi đúng phiên bản đó. Phân tích lỗi chi tiết lấy từ test nội bộ có nhãn, không cần lấy nhãn ẩn của Kaggle.
