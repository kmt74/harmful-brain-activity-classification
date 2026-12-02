# Split v5: cân phân phối nhãn và chất lượng gán nhãn theo bệnh nhân

Phát hành sau kiểm chứng ngày 03/12/2026; không thay hoặc xóa bundle v3/v4.

`preflight_windows.json` bổ sung 64 ID train/validation và hash nguồn đã kiểm chứng, được nhúng vào notebook 00/01 để kiểm tra dữ liệu trước khi train. Hash tensor thô đã mask phải khớp; hash chuẩn hóa chỉ để đối chiếu vì có thể khác số học giữa CPU/NumPy. Không chứa tensor hoặc tín hiệu test, không thay đổi mapping hay protocol. Chế độ `RUN_TRAIN=False` chỉ kiểm tra, không chạy backbone.

| Phần | Mẫu | Bệnh nhân | Tỷ lệ mẫu |
|---|---:|---:|---:|
| Train | 85.410 | 1.560 | 79,972% |
| Validation | 10.733 | 195 | 10,050% |
| Test | 10.657 | 195 | 9,978% |

Mapping SHA-256: `097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c`.

`pairwise_design_acceptance.csv` đo 63 tiêu chí giữa cả ba cặp tập. `patient_coverage_audit.csv` báo số bệnh nhân và tập trung trọng số từng lớp. `split_manifest.json` ghi đầy đủ mục tiêu, sai số và protocol. `design_warmstart_folds.csv` chỉ là điểm khởi đầu metadata của solver, **không phải mapping để train**. Chỉ dùng `train_folds.csv` đã pin.

Nghiệm do HiGHS 1.16.0 giải tuần tự với metadata warm start, sau các lượt thử SciPy/HiGHS và patient-swap không đạt toàn bộ ràng buộc; không dùng tín hiệu hoặc điểm model để tìm mapping. Ràng buộc phụ bệnh nhân/lớp và strata độ dài được nới để ưu tiên hard/soft/annotation distribution, vẫn giữ bệnh nhân nguyên vẹn và N hiệu dụng holdout ≥10. Đây là quy trình thiết kế đã chỉnh sửa dựa trên audit, không tuyên bố preregistration nghiên cứu.

Độc lập bệnh nhân/EEG/spectrogram và các giới hạn metadata được kiểm tra. Không suy ra toàn bộ P(X,Y) giống hệt nhau hoặc model chắc chắn không overfit. Bệnh nhân quá nhiều đoạn của một lớp bị giữ ở train; cần nêu giới hạn chọn mẫu có chủ đích. Mọi model v5 khởi tạo mới; checkpoint cũ có thể đã nhìn thấy bệnh nhân test v5.

Đã có audit trực tiếp 106.800 cửa sổ/11.138 file để trích 48 đặc trưng và hash nội dung. Các bảng tổng hợp nằm trong [báo cáo](../../reports/split_distribution_20261203/REPORT_VI.md); dữ liệu chi tiết dưới runs/ không commit. Signal quality certificate riêng tái sử dụng cache v3 khớp hash/preprocessing, ghép theo mapping mới và ghi rõ provenance; không nhầm thời gian ghép audit với thời gian đọc lại tín hiệu.

Tái kiểm tra bằng `scripts/validate_split_distribution.py`; đóng băng ứng viên bằng `scripts/freeze_verified_v5_split.py`. Thành viên chỉ nạp mapping nhúng sẵn trong notebook và giữ CREATE_SPLIT=False. Không đánh giá model trên test trong giai đoạn thiết kế/audit này.
