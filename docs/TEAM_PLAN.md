# Kế hoạch nhóm 5 người trong 15 ngày

**Thời gian:** 24/11–08/12/2026 (ngày 1 đến ngày 15, tính cả hai đầu). Tên người phụ trách sẽ thay cho TV1–TV5 khi nhóm cung cấp GitHub username. Mỗi người sở hữu một mảng chính và phải review ít nhất một PR của người khác.

## Phân công

| Thành viên | Phần chính | Đầu ra bắt buộc | Hạn nội bộ |
|---|---|---|---|
| **TV1 – Dữ liệu & tích hợp** | Tải dữ liệu qua Kaggle; kiểm tra schema, lỗi, số bệnh nhân và lớp; tạo fold theo `patient_id`; duy trì quy trình chạy | `docs/data_audit.md`, `data/processed/train_folds.csv` cục bộ, hướng dẫn chạy và PR tích hợp | Ngày 4; tích hợp ngày 13 |
| **TV2 – Khoa học thần kinh & EDA** | Đọc thuật ngữ ACNS và paper SPaRCNet; giải thích 6 mẫu; vẽ ví dụ tín hiệu, phổ, phân bố lớp/phiếu; rà soát diễn giải y khoa | `docs/neuroscience_background.md`, notebook EDA, 3–5 hình dùng trong báo cáo | Ngày 6; rà soát ngày 13 |
| **TV3 – Baseline đặc trưng** | Xử lý EEG thô; trích band power/PSD và đặc trưng đơn giản; huấn luyện baseline; lưu xác suất 6 lớp | `src/hms_eeg/features.py`, `src/hms_eeg/baseline.py`, dự đoán theo `label_id`, bảng kết quả | Ngày 10 |
| **TV4 – Mô hình học sâu** | Dùng spectrogram Kaggle; dựng CNN gọn; thử nhãn consensus so với phân bố phiếu; quản lý checkpoint và log | `src/hms_eeg/spectrogram_model.py`, script train/infer, dự đoán theo `label_id`, ablation nhỏ | Ngày 11 |
| **TV5 – Đánh giá & báo cáo** | Khóa giao thức và metric; đối chiếu baseline/CNN trên cùng fold; confusion matrix, phân tích lỗi; ghép báo cáo/slide | `src/hms_eeg/evaluation.py`, bảng/biểu đồ, báo cáo và slide cuối | Giao thức ngày 3; bản nháp ngày 13; cuối ngày 15 |

**Phụ thuộc:** TV1 hoàn thành fold trước khi TV3/TV4 huấn luyện; TV5 công bố định dạng dự đoán và metric trước ngày 3; TV2 đưa định nghĩa nhãn để TV3/TV4 diễn giải đúng. TV3 và TV4 dùng cùng tập test đã khóa.

## Lịch làm việc

| Ngày | Ngày tháng | Mốc chung |
|---|---|---|
| 1 | 24/11 | Chốt câu hỏi nghiên cứu, chủ repo, quyền truy cập Kaggle/GitHub, phân người. |
| 2 | 25/11 | TV1 kiểm kê `train.csv`; TV2 lập tài liệu 6 nhãn; TV5 chốt metric và định dạng dự đoán. |
| 3 | 26/11 | Chốt giao thức: chia theo bệnh nhân, seed, test fold cố định, không xem test khi chọn mô hình. |
| 4 | 27/11 | TV1 hoàn thành bảng dữ liệu, fold, kiểm tra rò rỉ; TV3/TV4 chạy smoke test đọc tín hiệu/spectrogram. |
| 5 | 28/11 | TV2 EDA phân bố nhãn và mức đồng thuận; TV3 dựng trích đặc trưng; TV4 chuẩn bị dataloader. |
| 6 | 29/11 | Review EDA, ví dụ EEG và PSD; chốt tập con chạy nhanh trên máy nhóm. |
| 7 | 30/11 | TV3 huấn luyện baseline đầu tiên; TV4 chạy CNN thử trên tập con. |
| 8 | 01/12 | So sánh kết quả validation; sửa lỗi xử lý và lưu cấu hình thực nghiệm. |
| 9 | 02/12 | TV3 hoàn thiện baseline; TV4 chạy CNN toàn bộ hoặc tập con đã khai báo rõ. |
| 10 | 03/12 | Khóa baseline và kết quả validation; TV5 bắt đầu bảng so sánh. |
| 11 | 04/12 | TV4 hoàn thành CNN, thử nhãn cứng và nhãn phân bố phiếu. |
| 12 | 05/12 | Đánh giá một lần trên test fold đã khóa; phân tích nhầm lẫn, số phiếu và độ bất định. |
| 13 | 06/12 | Tích hợp code, báo cáo nháp, slide nháp; review chéo từng phần. |
| 14 | 07/12 | Chạy lại quy trình từ đầu trên máy khác/Kaggle notebook; sửa lỗi tái lập, diễn tập thuyết trình. |
| 15 | 08/12 | Chốt repo, báo cáo, slide, bảng phân công đóng góp và bản trình diễn. |

## Quy tắc phối hợp

- Mỗi thành viên mở PR vào `main`; PR ghi lệnh chạy, dữ liệu đầu vào, kết quả và giới hạn. Không push trực tiếp kết quả chưa kiểm tra vào `main`.
- Mỗi mô hình xuất một CSV dự đoán gồm `label_id` và sáu cột xác suất theo thứ tự trong `src/hms_eeg/constants.py`.
- Dữ liệu, checkpoint và khóa Kaggle giữ cục bộ. Repo chỉ chứa mã, tài liệu, hình đã được phép chia sẻ và bảng kết quả tổng hợp.
- Nếu máy yếu: ưu tiên baseline và một CNN nhỏ trên tập con đã mô tả; không hy sinh phép chia theo bệnh nhân để lấy điểm đẹp.

## Tiêu chí hoàn thành

1. Người khác chạy được script kiểm kê và tạo fold từ `train.csv`.
2. Có ít nhất hai mô hình trên cùng test fold và bảng metric đối chiếu.
3. Có hình EEG/spectrogram và giải thích ít nhất hai trường hợp mô hình nhầm.
4. Báo cáo nói rõ đây là phân loại **mẫu EEG** ở bệnh nhân nặng, không chẩn đoán nhiều bệnh.
5. Báo cáo ghi nguồn dữ liệu, tài liệu thuật ngữ, phiên bản thư viện, seed, phần dữ liệu đã dùng và giới hạn nghiên cứu.
