# Phân loại các mẫu hoạt động điện não bất thường từ EEG

**Việc làm tiếp:** xem [kế hoạch v5](docs/NEXT_STEPS_V5.md). Giữ ZIP lần chạy v3/v4; v5 phải train mới.
**Notebook 00/01 cập nhật 03/12:** có bước kiểm tra dữ liệu trước khi train (64 cửa sổ thật và 63 tiêu chí metadata), không đổi mapping/hyperparameter. `RUN_TRAIN=False` chỉ kiểm tra dữ liệu/loss, không chạy backbone; notebook 01 vẫn mặc định True để Tiến train trên Kaggle. Xem [kết quả kiểm tra không train model](reports/data_pipeline_check_20261203/REPORT_VI.md).
Để nộp Kaggle, dùng [notebook inference của Tiến](notebooks/02_tien_kaggle_inference.ipynb), hỗ trợ trọng số v3/v4/v5 đã train xong.
Bản notebook v3/v4 để đọc/resume run cũ nằm trong [archive](notebooks/archive/README.md).

**Tiến — Small CNN (01/12/2026):** [notebook Kaggle đã triển khai](notebooks/01_tien_small_cnn.ipynb),
[hướng dẫn chạy và lấy kết quả](docs/TIEN_KAGGLE_RUNBOOK.md). Đã có model, checkpoint/resume và đánh giá cuối; bật GPU, Add Input HMS rồi Run All. Chưa có kết quả train đầy đủ HMS.
Log được ghi ra file theo từng batch/epoch; ZIP kèm trọng số, checksum và script nạp lại. Notebook kiểm tra lại toàn bộ dự đoán validation sau khi nạp `best.pt`; có chế độ chỉ đánh giá lại qua `RELOAD_RUN_DIR`.

**Cập nhật 03/12/2026 — split v5:** dùng [notebook chung cho năm backbone](notebooks/00_shared_hms_pipeline.ipynb).
Notebook tự chứa code chia/khóa split, audit, preprocessing spectrogram, KL loss và train loop;
mỗi người chỉ triển khai `build_model()`. Xem [đối chiếu báo cáo, phân công và việc còn thiếu](docs/SHARED_PIPELINE_REVIEW.md)
và [tổng hợp các nhánh](docs/BRANCH_INTEGRATION.md). Các mục baseline/phân công ban đầu bên dưới là bối cảnh lịch sử,
không thay cho giao thức mới. Đã chuẩn bị/audit dữ liệu HMS thật, chưa train năm backbone hoặc đánh giá model trên test.

**Split v5 đã khóa:** train 85.410 mẫu, validation 10.733, test 10.657 (9,978%), từ 106.800 mẫu/1.950 bệnh nhân.
Notebook nhúng sẵn mapping/checksum; giữ `CREATE_SPLIT=False`. Làm theo [join competition và Add Input](docs/KAGGLE_SETUP.md).
Cell cuối notebook đánh giá và xuất `results_summary.csv`, metric từng lớp, confusion matrix và learning curve để ghép kết quả cả năm người.

Bài tập lớn môn **Khoa học thần kinh** dựa trên cuộc thi [HMS – Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview). Mục tiêu là dự đoán phân bố xác suất của sáu mẫu EEG: **SZ, LPD, GPD, LRDA, GRDA, Other**. Đây là phân loại **mẫu tín hiệu EEG**, không phải phân loại sáu bệnh.

## Câu hỏi nghiên cứu

1. Đặc trưng phổ tần từ EEG thô phân biệt sáu mẫu tốt đến mức nào?
2. CNN học từ spectrogram có cải thiện so với baseline đặc trưng thủ công không?
3. Việc dùng phân bố biểu quyết của chuyên gia thay cho một nhãn cứng ảnh hưởng thế nào đến sai số và độ bất định?

## Phạm vi hoàn thành trong 15 ngày

- Một phép chia dữ liệu cố định theo `patient_id`, dùng chung cho mọi mô hình.
- EDA: phân bố nhãn, số phiếu, mức bất đồng của chuyên gia; ví dụ EEG/spectrogram và đặc trưng tần số.
- Baseline: đặc trưng phổ tần + mô hình tuyến tính hoặc cây; một CNN gọn trên spectrogram.
- Đánh giá: KL divergence trên phân bố phiếu, macro-F1 và confusion matrix trên nhãn consensus; phân tích lỗi theo từng lớp và mức đồng thuận.
- Báo cáo, slide và hướng dẫn tái lập thí nghiệm. Không đặt mục tiêu thay thế chẩn đoán lâm sàng hoặc leo leaderboard của cuộc thi đã đóng.

## Dữ liệu

Tải trực tiếp tại [Kaggle Data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) sau khi đăng nhập và đáp ứng điều kiện của Kaggle. Cần `train.csv`, `train_eegs/` và `train_spectrograms/`; có thể bắt đầu với `train.csv` và một tập con spectrogram để kiểm tra pipeline. **Không commit dữ liệu, checkpoint hoặc khóa API lên GitHub.** Xem [hướng dẫn dữ liệu](docs/DATA.md).

## Chạy baseline

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe scripts/audit_metadata.py --csv data/raw/train.csv
.venv\Scripts\python.exe scripts/plot_metadata.py --csv data/raw/train.csv --out reports/figures
.venv\Scripts\python.exe scripts/make_folds.py --csv data/raw/train.csv --out data/processed/train_folds.csv
.venv\Scripts\python.exe scripts/extract_features.py --csv data/raw/train.csv --eeg-dir data/raw/train_eegs --out data/processed/eeg_features.parquet
.venv\Scripts\python.exe scripts/train_baseline.py --split val
```

Để kiểm tra pipeline với ít dữ liệu, thêm `--max-rows 100` ở lệnh trích đặc trưng; tập con quá nhỏ có thể không đủ bệnh nhân hoặc lớp để huấn luyện. Kết quả validation được lưu tại `runs/baseline/metrics_val.json` và `predictions_val.csv`. Sau khi chốt mô hình, chạy `scripts/train_baseline.py --split test --unlock-test` đúng một lần. Xem [giao thức thực nghiệm](docs/METHODOLOGY.md).

Các script chỉ cung cấp **baseline phổ tần từ EEG thô**. Nhóm cần chạy trên dữ liệu thật, kiểm tra thời gian xử lý và tự phát triển CNN cùng phân tích khoa học thần kinh. Đầu vào là một nhãn xác suất gồm sáu lớp hoạt động EEG, không phải sáu bệnh đồng thời.

## Cấu trúc

```text
docs/             Giao thức, dữ liệu, kế hoạch, báo cáo và nguồn tham khảo
scripts/          Kiểm kê, chia fold, trích đặc trưng và huấn luyện baseline
src/hms_eeg/      Chuẩn hóa nhãn, đặc trưng và metric
tests/            Kiểm tra các bất biến quan trọng bằng dữ liệu tổng hợp
notebooks/        EDA và hình minh họa, không chứa dữ liệu thô
reports/          Bản báo cáo và slide cuối cùng
data/             Dữ liệu tải từ Kaggle, không được Git theo dõi
runs/             Checkpoint, log, dự đoán, không được Git theo dõi
```

## Phân công và mốc thời gian

Xem [kế hoạch 5 thành viên](docs/TEAM_PLAN.md): **Tiến — Small CNN; Nhương — ResNet-18; Thảo — EfficientNet-B0; Mạnh — EfficientNetV2-B3; Kiên — ConvNeXt-Tiny**.

Kế hoạch có checklist mã task, hạn, file bàn giao và người kiểm tra cho từng thành viên. Xem [notebook/bài báo/GitHub gợi ý theo vai trò](docs/REFERENCES.md) và [danh sách notebook nhóm cần tạo](notebooks/README.md). Các nguồn tham khảo chưa phải thực nghiệm đã chạy của nhóm.

Các mẫu để điền khi làm bài: [kiểm kê dữ liệu](docs/data_audit.md), [bối cảnh khoa học thần kinh](docs/neuroscience_background.md), [chọn mô hình](docs/MODEL_SELECTION.md), [quy trình spectrogram](docs/SPECTROGRAM_PROTOCOL.md), [bảng kết quả](reports/RESULTS_TEMPLATE.md).

## Tài liệu tham khảo

- [Trang cuộc thi HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview)
- [ACNS Standardized Critical Care EEG Terminology 2021](https://www.acns.org/UserFiles/file/ACNSStandardizedCriticalCareEEGTerminology_rev2021.pdf)
- [Development of Expert-Level Classification of Seizures and Rhythmic and Periodic Patterns During EEG Interpretation](https://pubmed.ncbi.nlm.nih.gov/36878708/)
- [Repo mẫu NeuroScience](https://github.com/duon9/NeuroScience) và [slide mẫu](https://www.canva.com/design/DAG7BgCUyZg/lBxC6k1A060ilNi-ULv3_A/edit) chỉ dùng để tham khảo cách trình bày, vì chúng nghiên cứu ảnh MRI và phình mạch não.
