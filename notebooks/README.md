# Notebooks của nhóm

Đã kiểm chứng phân phối bằng [bảng và thí nghiệm ngày 03/12](../reports/split_distribution_20261203/REPORT_VI.md).
Bản hiện hành dùng split **v5**. [Kế hoạch tiếp theo](../docs/NEXT_STEPS_V5.md).
[02_tien_kaggle_inference.ipynb](02_tien_kaggle_inference.ipynb) chỉ nạp model và xuất submission Kaggle; hỗ trợ Small CNN v3/v4/v5.
[Archive v3/v4](archive/README.md) để giữ khả năng resume run cũ; v5 train mới.

**Notebook của Tiến đã sẵn sàng chạy:** [01_tien_small_cnn.ipynb](01_tien_small_cnn.ipynb).
Small CNN 24.230 tham số, train/resume và xuất đánh giá validation ở cell cuối; dùng nguyên split/preprocessing/loss chung.
Xem [hướng dẫn Kaggle và bàn giao output](../docs/TIEN_KAGGLE_RUNBOOK.md). Chưa train đầy đủ HMS trên GPU.

## Notebook chung hiện hành

Mở [00_shared_hms_pipeline.ipynb](00_shared_hms_pipeline.ipynb) cho yêu cầu năm thành viên chạy năm backbone.
Notebook độc lập với repo, chứa mapping/manifest, audit, preprocessing, DataLoader, KL và train/final/test loop.
Split v5 từ dữ liệu thật và SHA-256 đã nhúng vào notebook; thành viên giữ `CREATE_SPLIT=False`, chỉ thêm competition HMS.
Xem [hướng dẫn join competition, Add Input và lưu output](../docs/KAGGLE_SETUP.md).
`build_model()` là phần việc của mỗi người. Kèm audit/split thật, không kèm EEG/spectrogram hay kết quả train model.

## Các notebook theo kế hoạch ban đầu

Các tên dưới đây là **notebook cần tạo**, chưa phải notebook đã chạy. Phân công theo [TEAM_PLAN.md](../docs/TEAM_PLAN.md); nguồn tham khảo có link và hướng dẫn ở [REFERENCES.md](../docs/REFERENCES.md).

| Notebook dự kiến | Người tạo | Nội dung tối thiểu |
|---|---|---|
| `01_data_eda_baseline.ipynb` | TV1 | Gắn dữ liệu, audit, fold theo bệnh nhân, hình EDA, gọi script đặc trưng/baseline và link output. |
| `02_model_research.ipynb` | TV2 | Bảng phương án, khởi tạo CNN, tensor giả/shape/số tham số, nguồn model/weights. |
| `03_spectrogram_dataset.ipynb` | TV3 | Đọc Parquet, kiểm tra offset, vẽ mẫu, tạo loader, kiểm tra target và batch thật. |
| `04_train_cnn.ipynb` | TV4 | Gắn model/loader, config/seed, gọi train/infer, lưu log/checkpoint và xuất dự đoán theo ID. |
| `05_evaluation_report.ipynb` | TV5 | Ghép nhãn/dự đoán, metric chung, confusion matrix, phân tích đồng thuận/lỗi và xuất hình. |

## Quy ước notebook trên Kaggle

1. Cell đầu ghi người làm, mục tiêu, nguồn notebook đã tham khảo, ngày chạy và version; nếu dựa vào notebook ngoài phải ghi phần đã sửa.
2. Tách cấu hình đường dẫn dữ liệu, fold, seed, batch size và output để người khác sửa được. Ghi phiên bản thư viện/GPU thực dùng; cài repo/dependency trước khi import.
3. Dùng cùng `train_folds.csv` của TV1. Code dùng lại chuyển vào `src/hms_eeg/` hoặc `scripts/`; notebook chủ yếu điều phối, kiểm tra và vẽ hình.
4. Với dữ liệu lớn, lưu output trong `/kaggle/working/` và Save Version để bàn giao; ghi URL phiên bản/output vào tài liệu tương ứng. `runs/` và `data/processed/` không được Git theo dõi.
5. Export `.ipynb` vào thư mục này sau khi chạy; bỏ output chứa dữ liệu thô, token và đường dẫn bí mật. Không commit checkpoint/data thô; giữ bảng tổng hợp/hình được phép chia sẻ trong `reports/`.
6. Ghi đúng trạng thái: chưa chạy, kiểm tra một batch, train tập con hay train đầy đủ. Chưa dùng test fold 0 trong các notebook nghiên cứu; chỉ đánh giá cuối sau khi khóa phương pháp.

Mỗi notebook có thể chạy trên Kaggle nhưng phải có mã/cấu hình và hướng dẫn nhận output để một thành viên khác chạy lại được. Không bắt buộc sao chép toàn bộ pipeline của notebook đoạt giải.
