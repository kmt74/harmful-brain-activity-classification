# Phân loại các mẫu hoạt động điện não bất thường từ EEG

**Bản hiện hành — v6-hybrid 90/5/5 (05/12/2026):** [giao thức chung và quy tắc early stopping](docs/PROTOCOL_V6.md).
Train **96.106**, validation **5.332**, test **5.362** đoạn; nguyên bệnh nhân, cùng mapping cho cả năm backbone.

- [Notebook 00 — mẫu chung](notebooks/00_shared_hms_pipeline.ipynb): chuẩn bị dữ liệu và hợp đồng backbone.
- [Notebook 01 — Tiến / Small CNN](notebooks/01_tien_small_cnn.ipynb): sẵn sàng train trên Kaggle.
- [Hướng dẫn Kaggle](docs/KAGGLE_SETUP.md), [hướng dẫn Tiến và lấy ZIP/log/trọng số](docs/TIEN_KAGGLE_RUNBOOK.md).

**Loss train chung:** [hybrid KL + Hard CE + Focal có gate](docs/HYBRID_LOSS.md), cấu hình thử nghiệm chưa có kết quả HMS chứng minh tốt hơn KL. Validation chấm KL thuần. Soft CE chỉ để theo dõi.

**Cả năm người:** validation mỗi epoch, early stopping patience 4 theo KL validation, tối đa 15 epoch; dùng `best.pt` thay vì mặc định epoch cuối. Giữ test khóa trong lúc phát triển. `RUN_TRAIN=False` chỉ kiểm tra dữ liệu/loss, không chạy backbone. V6 phải train mới; notebook v3/v4/v5 giữ trong [archive](notebooks/archive/README.md).

V6 cân nhãn và 48 đặc trưng tín hiệu khi chia; vẫn có độ lệch còn lại và lịch sử tiếp xúc dữ liệu từ v5, xem [bundle và giới hạn](artifacts/hms_shared_split_v6_hybrid/README.md). Không cam kết cùng phân phối tuyệt đối hoặc không overfitting. Chưa train model v6 trong lần phát hành này.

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
