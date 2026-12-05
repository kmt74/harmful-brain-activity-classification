# Kiểm tra phương án 90/5/5 — 05/12/2026

Chỉ giải bài toán chia theo metadata, đọc đặc trưng/hash tín hiệu đã trích và kiểm chứng kết quả. Không train hay chạy forward backbone, không chấm điểm model trên test, không đổi notebook hoặc mapping v5. Ứng viên chỉ dùng để xem xét, không phải split đã phát hành.

## Kết quả và phạm vi

| Tập | Số đoạn | Bệnh nhân | Tỷ lệ đoạn |
|---|---:|---:|---:|
| Train | 96.109 | 1.754 | 89,9897% |
| Validation | 5.326 | 98 | 4,9869% |
| Test | 5.365 | 98 | 5,0234% |

Cả ba tập đủ sáu lớp, không giao patient/EEG/spectrogram ID, không có raw/normalized-window hash giao tập. Cả 63 tiêu chí từng cặp đạt các ngưỡng hard/soft marginal, mean agreement và annotation/soft-target có điều kiện theo lớp như audit v5. Chênh hard marginal lớn nhất 0,6111 điểm phần trăm; soft mean lớn nhất 0,6377 điểm phần trăm. Các ngưỡng là thiết kế của nhóm, không phải chứng nhận thống kê phổ quát.

Test giữ nguyên ứng viên metadata 5% đã tìm ngày 03/12: 5.365 đoạn/98 bệnh nhân. Validation có số bệnh nhân theo lớp SZ/LPD/GPD/LRDA/GRDA/Other là 41/20/18/25/51/48; test tương ứng 55/17/15/22/49/53. Một người có thể có nhiều lớp. Trong mỗi holdout, chỉ số N hiệu dụng theo trọng số đoạn mỗi lớp ít nhất 10; không diễn giải đây là số mẫu độc lập hay bảo đảm đủ lực thống kê.

## Các lượt thử và điều kiện được nới

1. Giữ test 5% cố định, tìm validation 5% với 158 ràng buộc chặt: solver báo **Infeasible** sau 30,875 giây. Chỉ áp dụng cho test cố định và hệ ràng buộc này.
2. Chọn đồng thời cả hai holdout với cùng ràng buộc chặt: **Time limit reached** sau 120,954 giây, không có nghiệm. Hết giờ không chứng minh vô nghiệm.
3. Giữ test 5% cố định; thử độ nhạy bằng cách nới hai điều kiện phụ: số bệnh nhân mỗi lớp từ ±40% lên ±60% tương đối quanh mục tiêu; số bệnh nhân trong nhóm độ dài bản ghi từ ±25% lên ±50% tương đối, có floor/ceil. Tìm được nghiệm đầu tiên sau **116,235 giây**; không tìm nhiều ứng viên rồi chọn theo điểm model hoặc tín hiệu.

Các điều kiện chính không đổi: mỗi holdout 97 hoặc 98 bệnh nhân, số đoạn quanh 5% với sai số ±0,5% tương đối; hard/soft mass và strata toàn cục ±2% tương đối; annotation theo lớp ±2 điểm phần trăm và conditional-soft ±2,5 điểm so với toàn lớp; agreement toàn cục ±0,5 điểm; trần đóng góp một bệnh nhân/lớp 35%, N hiệu dụng mỗi lớp ít nhất 10. Kiểm tra lại cả 158 ràng buộc cho từng holdout và 63 tiêu chí giữa ba tập đều đạt. Đạt các điều kiện này không có nghĩa mọi điều kiện gốc đã được giữ nguyên: hai điều kiện phụ đã được nới như trên.

## Vì sao chưa khuyến nghị đổi chỉ để chữa overfitting

Audit 48 đặc trưng × bảy nhóm (toàn bộ và sáu lớp) × ba cặp × hai đơn vị (đoạn/trung vị bệnh nhân) cho 2.016 SMD: trung vị |SMD| **0,1293**, lớn nhất **1,1523**, có 686 so sánh >0,2. Lớn nhất ở thay đổi theo thời gian vùng RL của GPD giữa validation (18 bệnh nhân) và test (15 bệnh nhân). Các phép so sánh có phụ thuộc; 0,2 chỉ là cờ mô tả, không phải kiểm định tương đương.

V5 hiện tại, với cùng 2.016 phép so sánh và cache, có trung vị 0,1098, lớn nhất 0,7155 và 537 so sánh >0,2. Ứng viên 90/5/5 này chưa cho thấy cân tín hiệu tốt hơn v5. Không dùng audit này để tiếp tục tìm split có điểm model đẹp.

Trong test ứng viên có 68 bệnh nhân từng thuộc train v5 và 12 từng thuộc validation v5. Không chấm checkpoint v5 trên test này rồi báo kết quả độc lập. Train lại từ đầu là cần thiết nếu đổi split, nhưng không xóa lịch sử đã dùng dữ liệu trong phát triển; cần công bố giới hạn đó. Ứng viên test cũng không đại diện mọi hình thái EEG hoặc thông tin bệnh viện/thiết bị chưa đo.

Không có tỷ lệ chia bảo đảm tránh overfitting. Early stopping/chọn checkpoint đang hoạt động trong run v5: dừng epoch 13, chọn epoch 9 với validation KL 0,9320. Tính lại prior từ phân bố nhãn train v5 (không fit model): validation KL 1,3734; checkpoint người dùng gửi giảm khoảng **32,14% KL so với prior này**. Đây là cải thiện validation trên cùng v5, không phải điểm test hoặc bảo đảm chất lượng ứng dụng.

Hướng thực tế là giữ baseline đã chạy và giới hạn tuning theo validation; nếu thử giảm learning rate, dropout hoặc augmentation, phải ghi thành cấu hình mới và thống nhất ngân sách giữa các model. Giữ test khóa. Muốn so riêng backbone, không thay các thành phần chung riêng cho một người. Không yêu cầu train và validation loss phải bằng nhau.

## Tệp và tái lập

`summary.json` giữ kết quả cả ba lượt, `constraint_checks.csv` là ràng buộc cho hai holdout của ứng viên khả thi, `pairwise_checks.csv` là 63 tiêu chí, `class_coverage.csv` và `signal_distances.csv` giữ số liệu tổng hợp. Mapping ứng viên chỉ ở `runs/split_90_5_5_aux_check_20261205/candidate_mapping.csv`, SHA256 `108a90d43382c6a1e10b324595faeac873ab8f7f0019c586ab45716779d94a10`.

`scripts/check_split_90_5_5.py` dùng helper `scripts/check_test5_feasibility.py`, solver HiGHS 1.16.0. Dùng `--joint` cho lượt 2, `--relax-auxiliary` cho lượt 3; output phải là thư mục mới. Ngân sách thật của mỗi lượt là 120 giây; trường kế thừa `criteria.solver_time_limit_seconds=240` trong hai log cũ không phải budget thực tế (xem `solver_seconds`, `actual_solver_budget_seconds` và mô tả lượt ở trên).

```powershell
python scripts/check_split_90_5_5.py --data-root D:\Datasets\hms-harmful-brain-activity-classification --test-candidate runs/test5_feasibility_20261203/all_patients_candidate.csv --feature-cache runs/split_distribution_check_20261203/window_features.parquet --output runs/new_90_5_5_check --relax-auxiliary
```

Nếu thiếu ứng viên test hoặc cache, xem báo cáo test5 ngày 03/12 và script trích đặc trưng. Tất cả phép kiểm tra trong báo cáo này không tạo trọng số model, không dùng model test scores để chọn membership.
