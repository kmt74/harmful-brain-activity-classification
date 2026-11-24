# Kế hoạch 5 người trong 15 ngày

**Thời gian:** 24/11–08/12/2026, tính cả hai đầu. Điền tên nhóm vào TV1–TV5. Mỗi người sở hữu một phần chính, có ít nhất một người khác kiểm tra kết quả trước khi gộp vào `main`.

## Phần khung đã có trên nhánh `kmnt`

- Tài liệu dữ liệu, thuật ngữ, giao thức train/validation/test và khung báo cáo.
- Script kiểm kê và vẽ hai biểu đồ đầu tiên từ `train.csv`, tạo 5 fold không trùng bệnh nhân, trích đặc trưng phổ tần từ EEG thô.
- Baseline logistic regression, dự đoán sáu xác suất, KL divergence, macro-F1, confusion matrix và kết quả so với prior lớp.
- Kiểm tra tự động bằng dữ liệu tổng hợp. **Chưa có kết quả trên dữ liệu HMS thật.**

## Phân công còn lại

| Người | Việc chính | Đầu ra cần bàn giao | Hạn |
|---|---|---|---|
| **TV1 – Dữ liệu và chạy thử** | Tải dữ liệu HMS theo điều kiện Kaggle; chạy audit/fold/trích đặc trưng; kiểm tra offset, thiếu kênh, lỗi file và thời gian chạy; cố định tập con nếu máy yếu | `docs/data_audit.md`, bảng số người/EEG/đoạn theo fold, log lệnh chạy, tệp đặc trưng cục bộ | Ngày 4; kiểm tra tái lập ngày 13 |
| **TV2 – Khoa học thần kinh và EDA** | Giải thích sáu mẫu theo ACNS; rà hai biểu đồ metadata đã có; tìm ví dụ EEG/spectrogram và bổ sung phân tích dải tần, mức bất đồng, nhiễu tín hiệu | `docs/neuroscience_background.md`, notebook EDA, 3–5 hình có chú thích và nguồn | Ngày 6; duyệt báo cáo ngày 13 |
| **TV3 – Baseline và phân tích lỗi** | Chạy baseline có sẵn trên dữ liệu thật; kiểm tra mất cân bằng lớp, xác suất và metric theo lớp; thử tối đa 1–2 cải tiến đã ghi trước (ví dụ thời lượng cửa sổ hoặc mô hình cây) trên validation | Bảng KL/F1/prior, dự đoán validation, biểu đồ lỗi và mô tả cấu hình tốt nhất | Ngày 9; khóa cấu hình ngày 11 |
| **TV4 – CNN spectrogram** | Xây dataloader theo `spectrogram_label_offset_seconds`; huấn luyện CNN gọn; xuất đúng sáu xác suất và `label_id`; nếu đủ thời gian thử nhãn cứng so với phân bố phiếu | Mã train/infer, log loss, dự đoán validation, checkpoint cục bộ, bảng ablation | Ngày 10; khóa cấu hình ngày 11 |
| **TV5 – Đánh giá và báo cáo** | Kiểm tra cùng fold và cùng metric cho hai mô hình; tổng hợp kết quả, confusion matrix và 2–3 ca phân tích; ghép báo cáo, slide, bảng đóng góp | Bảng so sánh có mẫu số, báo cáo 10–15 trang, slide 10–12 trang, hướng dẫn chạy lại | Giao thức ngày 3; nháp ngày 13; cuối ngày 15 |

**Phụ thuộc:** TV1 khóa fold trước khi TV3/TV4 huấn luyện; TV5 cung cấp định dạng dự đoán và metric vào ngày 3; TV2 rà soát giải thích sinh lý thần kinh trong báo cáo. TV3/TV4 chỉ dùng fold 1 để chọn mô hình. Fold 0 chỉ mở ngày 12.

## Lịch 15 ngày

| Ngày | Ngày tháng | Mốc kiểm tra |
|---|---|---|
| 1 | 24/11 | Chốt người phụ trách, quyền truy cập Kaggle, dung lượng và máy chạy; đọc README/giao thức. |
| 2 | 25/11 | TV1 tải metadata và một số file EEG; chạy audit/fold/feature smoke test. TV2 lập sơ đồ sáu nhãn. |
| 3 | 26/11 | Khóa seed 42, fold 0/1/2–4, KL chính và định dạng dự đoán; ghi vào báo cáo. |
| 4 | 27/11 | TV1 hoàn thành audit, kiểm tra rò rỉ và bắt đầu trích đặc trưng toàn bộ hoặc tập con cố định. |
| 5 | 28/11 | TV2 vẽ phân bố nhãn/phiếu; TV3 chạy baseline đầu tiên; TV4 đọc spectrogram Parquet và kiểm tra offset. |
| 6 | 29/11 | Review hình EEG, PSD và bất đồng chuyên gia; TV4 hoàn thành dataloader. |
| 7 | 30/11 | TV3 báo KL/F1 validation và prior; TV4 train CNN trên tập con. |
| 8 | 01/12 | TV3 phân tích lớp yếu; TV4 chỉnh lỗi đọc spectrogram, log loss và kiểm tra xác suất. |
| 9 | 02/12 | TV3 chốt tối đa hai cải tiến baseline trên validation; TV5 chuẩn bị bảng so sánh. |
| 10 | 03/12 | TV4 hoàn thành CNN validation; kiểm tra cùng số mẫu và fold với baseline. |
| 11 | 04/12 | Chốt cấu hình hai mô hình; nếu đủ tài nguyên hoàn thành thí nghiệm nhãn cứng/phiếu. |
| 12 | 05/12 | Fit lại trên fold 1–4, đánh giá fold 0 đúng một lần; ghi metric và ca lỗi. |
| 13 | 06/12 | Tích hợp mã, báo cáo/slide nháp; review chéo phần dữ liệu và diễn giải y khoa. |
| 14 | 07/12 | Chạy lại theo README trên máy khác hoặc Kaggle Notebook; sửa lỗi tái lập, diễn tập thuyết trình. |
| 15 | 08/12 | Chốt repo, báo cáo, slide, phân công đóng góp và bản trình diễn. |

## Điều kiện hoàn thành

1. Có bảng số bệnh nhân, EEG và đoạn theo từng fold; không có bệnh nhân ở nhiều fold.
2. Có baseline và CNN trên cùng test fold, kèm KL chính, macro-F1 phụ và prior để đối chiếu.
3. Có ít nhất hai ca mô hình nhầm được minh họa bằng EEG/spectrogram và giải thích có giới hạn.
4. Báo cáo ghi rõ phiên bản dữ liệu, số hàng thực dùng, seed, lệnh chạy, môi trường, thời gian huấn luyện và đóng góp từng người.
5. Kết luận mô tả **sáu mẫu hoạt động EEG**, không suy diễn thành chẩn đoán sáu bệnh riêng biệt.
