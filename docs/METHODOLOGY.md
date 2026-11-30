# Giao thức thực nghiệm

> **Giao thức hiện hành 30/11/2026:** [00_shared_hms_pipeline.ipynb](../notebooks/00_shared_hms_pipeline.ipynb)
> và [SHARED_PIPELINE_REVIEW.md](SHARED_PIPELINE_REVIEW.md) quy định bảng năm backbone, KL batchmean chung,
> **80% train / 10% validation / 10% test**, dùng fold 2–9 train / fold 1 validation / fold 0 test trong 10 fold,
> manifest v3 bắt buộc. Split thật đã khóa: train 85.405 / val 10.677 / test 10.718; notebook nhúng sẵn mapping/checksum.
> Khởi tạo SGKF không shuffle rồi cân metadata hard/soft theo bệnh nhân, seed 42; không dùng điểm model để chia.
> Mỗi notebook có cell đánh giá cuối và xuất summary/metric từng lớp/confusion matrix/learning curve cùng schema.
> Các quy ước 5 fold/60–20–20 và script baseline bên dưới là lịch sử, không dùng để tạo split chính thức mới. Bảng mới chỉ khác model;
> baseline EEG thô và thí nghiệm nhãn cứng trong phần dưới là đối chứng lịch sử/mở rộng.
> Soft CE và KL có cùng gradient khi giữ nguyên target/reduction/trọng số, nên không chia thành hai giải pháp chính.

## Đơn vị dự đoán

Một hàng trong `train.csv` tương ứng một đoạn EEG có offset và bộ phiếu chuyên gia. Mô hình trả sáu xác suất không âm, tổng bằng 1, theo thứ tự `seizure_vote`, `lpd_vote`, `gpd_vote`, `lrda_vote`, `grda_vote`, `other_vote`.

## Chia dữ liệu và chống rò rỉ

- Dùng `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, nhóm theo `patient_id`.
- Fold 0 là test được khóa, fold 1 là validation, fold 2–4 là train.
- Tính mọi tham số chuẩn hóa, chọn đặc trưng, cân bằng lớp và tăng cường dữ liệu chỉ từ train.
- Nếu nhiều nhãn dùng chung một `eeg_id`, vẫn bảo đảm toàn bộ các hàng đó cùng fold qua `patient_id`.
- Chỉ xem test một lần sau khi đã chốt mô hình bằng validation. Không dùng điểm Kaggle leaderboard làm kết quả chính.

## Mô hình tối thiểu

1. **Baseline phổ tần:** `extract_features.py` đọc EEG thô, lấy log band power từ Welch PSD ở 50 giây và 10 giây giữa; `train_baseline.py` điền thiếu, chuẩn hóa và huấn luyện logistic regression trên nhãn consensus. Mọi bước học tham số chỉ fit trên train. Script xuất xác suất sáu lớp, so với baseline dự đoán prior từ phân bố phiếu của train.
2. **CNN spectrogram:** dùng spectrogram Kaggle, một kiến trúc gọn, seed cố định; xuất sáu xác suất softmax. Giới hạn số epoch và dùng early stopping trên validation.
3. **Thí nghiệm nhãn:** cùng kiến trúc CNN, đối chiếu cross-entropy với `expert_consensus` và cross-entropy/KL với phân bố phiếu chuẩn hóa. Chỉ làm nếu còn thời gian/tài nguyên; hai mô hình đầu là phạm vi bắt buộc.

## Chỉ số

- **Chính:** KL divergence trung bình giữa phân bố phiếu thực `q` và xác suất dự đoán `p`: `sum(q * log(q / p))`, có epsilon để tránh `log(0)`. Càng thấp càng tốt.
- **Phụ:** macro-F1, balanced accuracy, confusion matrix theo nhãn `expert_consensus`.
- **Phân tích:** metric theo lớp, số phiếu và độ bất đồng; so sánh hiệu năng với baseline đoán prior lớp.
- Ghi số người, số EEG và số đoạn trong từng phần train/validation/test. Không trình bày độ chính xác từng đoạn như độ chính xác từng bệnh nhân.
- `train_baseline.py --split val` fit trên fold 2–4 và đánh giá fold 1; `--split test --unlock-test` fit lại trên fold 1–4 và đánh giá fold 0. Việc mở khóa test là quyết định cuối sau khi chốt phương pháp bằng validation.

## Kết quả tối thiểu cần nộp

Một bảng đối chiếu cùng test fold, các đường loss train/validation, confusion matrix, 2–3 ví dụ EEG/spectrogram và một đoạn phân tích trường hợp chuyên gia bất đồng. Không gắn nhãn “chẩn đoán bệnh” cho đầu ra của mô hình.
