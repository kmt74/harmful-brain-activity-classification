# Phân loại các mẫu hoạt động điện não bất thường từ EEG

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

## Bắt đầu

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe scripts/audit_metadata.py --csv data/raw/train.csv
.venv\Scripts\python.exe scripts/make_folds.py --csv data/raw/train.csv --out data/processed/train_folds.csv
```

Hai script đầu chỉ kiểm kê nhãn và tạo fold, **chưa huấn luyện mô hình**. Mọi bước huấn luyện tiếp theo phải dùng `train_folds.csv` và ghi cấu hình thí nghiệm vào `runs/`.

## Cấu trúc

```text
docs/             Giao thức, dữ liệu, kế hoạch, báo cáo và nguồn tham khảo
scripts/          Công cụ kiểm kê dữ liệu và chia fold
src/hms_eeg/      Mã chung và mô hình do nhóm phát triển
notebooks/        EDA và hình minh họa, không chứa dữ liệu thô
reports/          Bản báo cáo và slide cuối cùng
data/             Dữ liệu tải từ Kaggle, không được Git theo dõi
runs/             Checkpoint, log, dự đoán, không được Git theo dõi
```

## Phân công và mốc thời gian

Xem [kế hoạch 5 thành viên trong 15 ngày](docs/TEAM_PLAN.md). Mỗi thành viên có một issue riêng; người phụ trách được điền bằng GitHub username của nhóm khi có danh sách.

## Tài liệu tham khảo

- [Trang cuộc thi HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview)
- [ACNS Standardized Critical Care EEG Terminology 2021](https://www.acns.org/UserFiles/file/ACNSStandardizedCriticalCareEEGTerminology_rev2021.pdf)
- [Development of Expert-Level Classification of Seizures and Rhythmic and Periodic Patterns During EEG Interpretation](https://pubmed.ncbi.nlm.nih.gov/36878708/)
- [Repo mẫu NeuroScience](https://github.com/duon9/NeuroScience) và [slide mẫu](https://www.canva.com/design/DAG7BgCUyZg/lBxC6k1A060ilNi-ULv3_A/edit) chỉ dùng để tham khảo cách trình bày, vì chúng nghiên cứu ảnh MRI và phình mạch não.
