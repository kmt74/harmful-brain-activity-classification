# Kiểm tra khả thi: test khoảng 5% theo bệnh nhân — 03/12/2026

Đây là thí nghiệm chỉ dùng metadata và đặc trưng mô tả đã trích từ tín hiệu. Không tạo/train backbone, không tính điểm dự đoán trên test, không thay mapping v5 và không cập nhật notebook sang ứng viên này.

## Câu trả lời có bằng chứng

Tìm được một ứng viên test 5.365/106.800 đoạn (**5,0234%**) từ **98/1.950 bệnh nhân**. Phần phát triển còn 101.435 đoạn/1.852 bệnh nhân. Đủ sáu lớp, nguyên bệnh nhân; không giao patient/EEG/spectrogram ID hoặc exact raw/normalized-window hash giữa hai phần.

| Lớp | Đoạn test | Bệnh nhân có lớp này | Chỉ số N hiệu dụng theo trọng số đoạn |
|---|---:|---:|---:|
| SZ | 1.038 | 55 | 35,968 |
| LPD | 732 | 17 | 10,210 |
| GPD | 844 | 15 | 10,987 |
| LRDA | 840 | 22 | 12,178 |
| GRDA | 952 | 49 | 22,294 |
| Other | 959 | 53 | 13,827 |

Một bệnh nhân có thể có nhiều lớp, nên không cộng cột số bệnh nhân. N hiệu dụng mô tả mức tập trung số đoạn, không chứng minh số quan sát độc lập hay đủ lực thống kê cho mọi so sánh.

Chênh tỷ lệ nhãn cứng lớn nhất giữa test và 95% phát triển: **0,2802 điểm phần trăm**. Chênh trung bình nhãn mềm lớn nhất: **0,3589 điểm phần trăm**. Bệnh nhân chi phối nhiều nhất một lớp test chiếm khoảng **16,55%** số đoạn lớp đó.

## Điều kiện tìm nghiệm

`scripts/check_test5_feasibility.py` giải bài toán membership nhị phân theo bệnh nhân, cố định trước 158 ràng buộc. Một holdout duy nhất; chưa tạo train/validation trong pool phát triển. Mục tiêu tìm nghiệm đầu tiên, không tối ưu điểm model hay độ lệch tín hiệu sau khi xem kết quả.

- Mục tiêu 5% số đoạn, sai số ±0,5% tương đối quanh lượng mục tiêu; số bệnh nhân 97 hoặc 98.
- Hard/soft mass và strata phiếu/đồng thuận toàn cục ±2% tương đối quanh lượng mục tiêu; số bệnh nhân mỗi lớp ±40% tương đối.
- Trong từng lớp: strata số phiếu/đồng thuận lệch tối đa 2 điểm phần trăm so với toàn bộ lớp; soft-target mean lệch tối đa 2,5 điểm phần trăm.
- Mean agreement toàn tập lệch tối đa 0,5 điểm phần trăm; cân nhóm độ dài bản ghi theo bệnh nhân với dung sai ±25% và floor/ceil.
- Trần đóng góp một bệnh nhân 35%/lớp, ràng buộc tuyến tính đủ để N hiệu dụng từng lớp ít nhất 10. Đây là tiêu chí thiết kế, không phải ngưỡng thống kê phổ quát.

Hệ ràng buộc 5% được tính riêng với fraction 0,05 ở các strata và mục tiêu. Không chỉ thay một hằng số trong bộ chia v5 hiện hành vốn phát hành cho holdout 10%.

Hai lượt solver được định trước, mỗi lượt có ngân sách 120 giây:

1. Chỉ chọn bệnh nhân từ test v5 cũ: solver báo **Infeasible** với toàn bộ các ràng buộc này. Kết luận chỉ áp dụng cho hệ ràng buộc và tập ứng viên này; không chứng minh mọi cách chọn test 5% đều bất khả thi.
2. Cho phép toàn bộ 1.950 bệnh nhân: tìm được nghiệm khả thi sau **19,53 giây**, dừng sau nghiệm đầu. Kiểm tra lại membership nguyên và cả 158 ràng buộc trên thang đo ban đầu đều đạt. Không chọn ứng viên bằng KL/F1 hoặc tín hiệu audit sau đó.

`constraint_checks.csv`, `candidate_class_coverage.csv` và `summary.json` lưu bằng chứng tổng hợp. Mapping ứng viên, log solver và status gốc được giữ cục bộ trong `runs/test5_feasibility_20261203/`, chưa là mapping phát hành.

## Những gì chưa bảo đảm

**Đủ sáu lớp và cân metadata không đồng nghĩa bao phủ mọi hình thái EEG hoặc P(X,Y) giống hệt nhau.** So sánh 48 đặc trưng × bảy nhóm (toàn bộ/sáu lớp) × hai đơn vị (đoạn/trung vị bệnh nhân) giữa development và test cho 672 khoảng cách SMD: trung vị |SMD| 0,1148, lớn nhất **0,8713**, 180 khoảng cách >0,2. Mốc 0,2 chỉ là cờ mô tả; không dùng p-value theo đoạn hoặc tuyên bố tương đương. Chi tiết trong `signal_distances.csv`.

Chênh lớn nhất là mức thay đổi theo thời gian vùng RP trong lớp GPD. LPD/GPD chỉ có 17/15 bệnh nhân dù có hàng trăm đoạn; không coi mọi đoạn là độc lập. Không có bảo đảm đại diện cho thông tin bệnh viện/thiết bị hoặc kiểu hình không được đo.

Ứng viên 98 bệnh nhân gồm **68 từng thuộc train v5, 12 thuộc validation v5, 18 thuộc test v5**. Vì vậy, không đánh giá checkpoint v5 hiện có trên ứng viên này rồi gọi là kết quả test độc lập. Train mới không xóa lịch sử đã sử dụng các bệnh nhân ấy trong phát triển hệ thống. Nếu áp dụng thiết kế mới phải công bố lại giao thức và lịch sử này; kết quả run cũ tiếp tục đánh giá theo split cũ.

## Tái lập phép kiểm tra metadata, không train model

Môi trường cần dependencies dự án và `highspy` (lượt này dùng 1.16.0):

```powershell
python scripts/check_test5_feasibility.py --data-root D:\Datasets\hms-harmful-brain-activity-classification --output runs/test5_check_new --seconds-per-pool 120
```

Chọn output mới; script không ghi đè thí nghiệm hoặc bundle v5. Hết thời gian mà không có nghiệm không đồng nghĩa bài toán vô nghiệm. Audit tín hiệu trong báo cáo dùng cache toàn bộ 106.800 cửa sổ đã xác minh checksum, không fit model và không lựa chọn lại membership sau khi xem các khoảng cách.
