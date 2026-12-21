# Phân loại các mẫu hoạt động điện não bất thường từ EEG

**Đợt 2 sau baseline — KL thuần:** [kế hoạch chạy và hướng dẫn Kaggle](docs/PHASE2_EXECUTION_PLAN.md), [khung báo cáo/slide](reports/phase2_release/REPORT_STRUCTURE_VI.md). Bộ mới gồm [00 template](notebooks/00_shared_hms_phase2.ipynb), [07 B3-KL đối chứng](notebooks/07_tien_b3_kl_control.ipynb), [08 EEG-to-image](notebooks/08_manh_eeg_to_image_b3.ipynb), [09 CWT](notebooks/09_thao_cwt_b3.ipynb), [10 CNN–Squeezeformer](notebooks/10_nhuong_cnn_squeezeformer.ipynb), [11 tổng hợp/ensemble](notebooks/11_kien_compare_ensemble.ipynb), [12 patient CV](notebooks/12_kien_nested_patient_cv.ipynb), [13 EDA/quality](notebooks/13_shared_eda_quality.ipynb). Các nhánh mới là adaptation, chưa có điểm train mới; notebook 01–06/đợt 1 bên dưới được giữ nguyên để tái lập.

**Kế hoạch hiện hành — v7, 06/12/2026:** [development → full-data fit → offline submission](docs/COMPETITION_V7.md).

**Khảo sát mở rộng 21/12/2026:** [roadmap nghiên cứu theo phase, các hướng mạnh và tiêu chí đánh giá cuối](docs/HMS_RESEARCH_ROADMAP.md), [ma trận thí nghiệm](artifacts/hms_research_plan/experiment_plan.json), [nguồn](reports/hms_research_survey_20261221/SOURCES.md) và [dàn ý slide](reports/hms_research_survey_20261221/SLIDE_OUTLINE.md). Ma trận này là danh sách hướng nghiên cứu; bộ đợt 2 ở trên triển khai phạm vi đã chốt, không yêu cầu chạy toàn bộ ma trận.

**Bản dễ đọc 07/12/2026:** mỗi notebook có **62 cell / khoảng 344 KB**, hiện code xử lý dữ liệu, loss, backbone, train và evaluation. Mapping nhúng được lưu gọn rồi khôi phục đúng checksum CSV cũ; cấu hình và luồng v7 giữ nguyên. Mặc định **USE_PRETRAINED=False cho mọi người** để bảng chính chỉ khác backbone. Có notebook.log, environment.json, traceback và pipeline_contract.json để debug/đối chiếu.
Development dùng 96.067 train / 10.733 validation theo bệnh nhân; sau khi chốt epoch, **train model mới trên đủ 106.800 dòng có nhãn**. Không giữ test nội bộ; Kaggle chấm test ẩn.

| Notebook | Người | Backbone |
|---|---|---|
| [00 mẫu chung](notebooks/00_shared_hms_pipeline.ipynb) | Cả nhóm | Chọn model, mặc định check |
| [01 Tiến](notebooks/01_tien_small_cnn.ipynb) | Tiến | Small CNN |
| [02 Nhương](notebooks/02_nhuong_resnet18.ipynb) | Nhương | ResNet-18 |
| [03 Thảo](notebooks/03_thao_efficientnet_b0.ipynb) | Thảo | EfficientNet-B0 |
| [04 Mạnh](notebooks/04_manh_efficientnetv2_b3.ipynb) | Mạnh | EfficientNetV2-B3 |
| [05 Kiên](notebooks/05_kien_convnext_tiny.ipynb) | Kiên | ConvNeXt-Tiny |
| [06 Tiến — thử thêm](notebooks/06_tien_efficientnet_b2.ipynb) | Tiến | EfficientNet-B2 |

**Cách tiện nhất:** notebook thành viên mặc định MODE="all". Một lần Run All tự nối development → chọn epoch → full train → xuất thử public submission, đồng thời tạo **submit_ready.ipynb**. Import file sinh sẵn, gắn output train và HMS, Internet OFF để nộp bằng suy luận. [Hướng dẫn đầy đủ cho từng bước và lỗi thường gặp](docs/KAGGLE_SETUP.md).

Nếu thiếu thời gian/quota, vẫn tách MODE develop / full_train. Validation mỗi epoch, early stopping patience 4 theo KL. Full fit không early stop bằng val đã đưa vào train. Phiên submit chỉ load final.pt, tạo `/kaggle/working/submission.csv`; public preview của phiên train chưa phải dự đoán test ẩn.

Đã ghép multi-scale spectrogram, mask train-only, AMP/cosine và ensemble xác suất tùy chọn. [Nguồn tham khảo và giới hạn SOTA](docs/HMS_SOTA_REVIEW_V7.md); hybrid chưa được chứng minh tốt hơn KL, không hứa điểm leaderboard. Tất cả model khởi tạo ngẫu nhiên trong bảng chính; bật pretrained cho backbone hỗ trợ là thí nghiệm riêng.

[Hướng dẫn Kaggle](docs/KAGGLE_SETUP.md), [hướng dẫn Tiến](docs/TIEN_KAGGLE_RUNBOOK.md). Notebook cũ giữ trong [archive](notebooks/archive/README.md); không trộn checkpoint v6/v7. Chưa train model v7 trong lần cập nhật này.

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

## Baseline EEG thô ban đầu (giao thức cũ)

Các lệnh dưới đây phục vụ scaffold baseline trước v7. Với kế hoạch hiện hành, dùng notebook thành viên và MODE develop/full_train/submit ở trên; không tạo mapping mới hoặc dùng test nội bộ của scaffold cho bảng so sánh v7.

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
