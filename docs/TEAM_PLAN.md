# Kế hoạch 5 người trong 15 ngày

**Thời gian:** 24/11–08/12/2026, tính cả hai đầu. Điền tên nhóm vào TV1–TV5. Mỗi người có đầu ra rõ ràng và ít nhất một người khác kiểm tra trước khi gộp vào `main`.

## Điểm xuất phát

Nhánh `kmnt` đã có script kiểm kê và vẽ metadata, chia fold theo bệnh nhân, trích đặc trưng EEG, huấn luyện baseline logistic regression và tính KL/F1/confusion matrix. Các phần này mới được kiểm thử bằng dữ liệu tổng hợp, **chưa chạy trên HMS thật**. Nhóm dùng Kaggle Notebook để gắn dữ liệu cuộc thi và chạy thí nghiệm nếu máy cá nhân không đủ tài nguyên.

## Phân công

| Người | Trách nhiệm chính | Đầu ra và hạn |
|---|---|---|
| **TV1 – Dữ liệu, EDA, baseline** | Làm gọn ba phần chuẩn bị: gắn dữ liệu HMS trên Kaggle, chạy audit/fold, kiểm tra offset và rò rỉ; vẽ phân bố nhãn/phiếu và vài ví dụ EEG; chạy baseline có sẵn trên validation. Rà thuật ngữ sáu mẫu để giải thích hình. | Điền `docs/data_audit.md`, `docs/neuroscience_background.md`; 3–5 hình có chú thích; bảng KL/F1 của baseline và prior. Audit + fold **ngày 3**, baseline + hình **ngày 6**. |
| **TV2 – Nghiên cứu kiến trúc mô hình** | Đọc tài liệu về phân loại mẫu EEG; so sánh 1D CNN trên EEG thô với các 2D CNN trên spectrogram theo chất lượng đầu vào, khả năng giải thích, thời gian train và độ khó. Chọn **một kiến trúc 2D CNN chính** đủ khả thi trong 15 ngày; đề xuất thông số ban đầu. | `docs/MODEL_SELECTION.md`: bảng so sánh 2–3 phương án, 2–4 nguồn chính, sơ đồ kiến trúc được chọn, ước lượng tài nguyên và tiêu chí thành công. Chốt **ngày 4**; hỗ trợ TV4 sửa mô hình đến ngày 10. |
| **TV3 – Nghiên cứu đầu vào và nhãn cho mô hình** | Khảo sát `train_spectrograms/`, `spectrogram_label_offset_seconds`, kích thước mẫu và cách cắt cửa sổ; chuẩn bị dataloader dùng đúng fold của TV1. So sánh loss cho nhãn consensus và phân bố phiếu; kiểm tra batch, NaN và thứ tự sáu lớp. | `docs/SPECTROGRAM_PROTOCOL.md`, dataloader và smoke test 1 batch, định dạng dự đoán `label_id` + sáu xác suất. Giao diện dữ liệu **ngày 4**, dữ liệu chạy được **ngày 6**; hỗ trợ TV4 đến ngày 10. |
| **TV4 – Huấn luyện mô hình chính** | Dựa trên quyết định của TV2 và dataloader TV3 để triển khai/train CNN trên Kaggle; theo dõi train/validation loss, lưu seed/checkpoint; xuất dự đoán validation. Nếu còn thời gian, đối chiếu nhãn cứng và nhãn phiếu trên cùng kiến trúc. | Mã train/infer, cấu hình, log, dự đoán validation, checkpoint cục bộ và bảng thử nghiệm. Chạy đầu tiên **ngày 7**, chốt cấu hình **ngày 11**. |
| **TV5 – Đánh giá và báo cáo** | Khóa giao thức và mẫu bảng kết quả; so sánh baseline với CNN trên cùng bệnh nhân/fold; phân tích confusion matrix, mức đồng thuận và 2–3 trường hợp sai; ghép báo cáo/slide, rà khả năng chạy lại. | Điền `reports/RESULTS_TEMPLATE.md`, báo cáo 10–15 trang, slide 10–12 trang, bảng đóng góp. Giao thức **ngày 3**, nháp **ngày 13**, hoàn tất **ngày 15**. |

## Checklist cụ thể và tiêu chí bàn giao

### TV1 – Dữ liệu, EDA, baseline

1. Tạo Kaggle Notebook, gắn dữ liệu HMS và ghi đường dẫn thực tế của `train.csv`, `train_eegs/`, `train_spectrograms/`. Ghi phiên bản/ngày truy cập; xác nhận có đủ file để chạy.
2. Chạy `scripts/audit_metadata.py` và `scripts/make_folds.py`; điền `docs/data_audit.md` với số bệnh nhân, EEG, đoạn, phiếu mỗi lớp và bảng số mẫu theo fold. Xác nhận **không có `patient_id` ở nhiều fold**.
3. Chạy `scripts/plot_metadata.py`; chọn 2–3 đoạn EEG/spectrogram minh họa có `eeg_id`, offset, nhãn và số phiếu. Điền phần mô tả sáu mẫu vào `docs/neuroscience_background.md`, nhờ TV2 rà thuật ngữ.
4. Chạy `scripts/extract_features.py --max-rows 100` để kiểm tra đường dẫn/định dạng, sau đó chạy trên tập đầy đủ hoặc tập con đã ghi rõ quy tắc chọn. Ghi lỗi file, kênh thiếu, thời gian chạy và số hàng thật dùng.
5. Chạy `scripts/train_baseline.py --split val`; bàn giao `metrics_val.json`, `predictions_val.csv`, KL/F1 của baseline và prior. **Chưa chạy fold 0.**

**Đạt khi:** TV3/TV4 nhận cùng `train_folds.csv`, TV5 nhận bảng audit và dự đoán baseline có `label_id` duy nhất; mọi số liệu đều ghi rõ số bệnh nhân và số đoạn.

### TV2 – Nghiên cứu và viết kiến trúc CNN

1. Đọc nguồn HMS, thuật ngữ ACNS và ít nhất hai nguồn về mô hình EEG; tóm tắt dữ liệu đầu vào, kiến trúc, cách đánh giá và giới hạn của từng nguồn, kèm link chính xác.
2. So sánh 1D CNN từ EEG thô với ít nhất hai cách dựng 2D CNN từ spectrogram. Trong `docs/MODEL_SELECTION.md`, ghi kích thước đầu vào, số lớp/khối, loss, khả năng chạy trên Kaggle, rủi ro và lý do chọn **một kiến trúc 2D CNN**.
3. Cùng TV3 chốt shape `(batch, channel, frequency, time)`. Viết `src/hms_eeg/spectrogram_model.py`: `forward` nhận một batch và trả **6 logits**, không cố định batch size.
4. Chạy một lần forward với tensor giả; ghi shape đầu vào/đầu ra và số tham số. Bàn giao sơ đồ mô hình, thông số ban đầu (batch size, learning rate, số epoch tối đa) cho TV4 vào ngày 4.

**Đạt khi:** TV4 có thể khởi tạo mô hình, đưa batch của TV3 qua `forward` và nhận tensor `(batch, 6)` hữu hạn; tài liệu giải thích vì sao chọn kiến trúc đó.

### TV3 – Spectrogram, dataloader và mục tiêu huấn luyện

1. Mở vài file `train_spectrograms/*.parquet`, xác định cột thời gian, các dải tần/kênh và cách `spectrogram_label_offset_seconds` ánh xạ tới cửa sổ gán nhãn. Vẽ hoặc in một mẫu để kiểm tra cửa sổ cắt đúng.
2. Ghi quy tắc cắt cửa sổ, xử lý NaN/giá trị cực đoan, log-transform và chuẩn hóa vào `docs/SPECTROGRAM_PROTOCOL.md`. Tham số chuẩn hóa phải lấy từ **train**, không lấy từ validation/test.
3. Viết `src/hms_eeg/spectrogram_dataset.py`: mỗi `label_id` trả tensor đầu vào, sáu phiếu đã chuẩn hóa theo thứ tự `VOTE_COLUMNS`, nhãn consensus và ID. Dùng file fold của TV1; không để bệnh nhân giao nhau giữa các tập.
4. Smoke test một batch: kiểm tra shape ổn định, mọi giá trị hữu hạn, target không âm và tổng sáu xác suất bằng 1. Bàn giao batch mẫu và hướng dẫn khởi tạo dataloader cho TV4 vào ngày 6.

**Đạt khi:** TV4 chạy được train/validation loader mà không phải tự đoán offset, thứ tự lớp hoặc cách xử lý file lỗi; TV5 đối chiếu được đầu ra bằng `label_id`.

### TV4 – Tích hợp, huấn luyện và xuất dự đoán

1. Ghép mô hình TV2 với dataloader TV3; đặt seed, lưu cấu hình và xác nhận một batch chạy được forward, loss, backward trên môi trường Kaggle.
2. Train trên fold 2–4, theo dõi KL/loss trên fold 1 sau mỗi epoch; lưu checkpoint tốt nhất theo **KL validation**. Dùng loss cho nhãn phân bố phiếu (`-sum(q * log_softmax(logits))`); nếu có thời gian, chạy thêm nhãn consensus để đối chiếu công bằng.
3. Xuất `predictions_val.csv` gồm `label_id` và đúng sáu cột xác suất theo `VOTE_COLUMNS`; kiểm tra không trùng/thiếu ID, xác suất hữu hạn, không âm, tổng bằng 1. Bàn giao learning curve, thời gian train, cấu hình và checkpoint cục bộ cho TV5.
4. Sau khi khóa mô hình ngày 11, fit lại trên fold 1–4, dự đoán fold 0 đúng một lần và lưu `predictions_test.csv`. Không dùng điểm test để thử thêm mô hình.

**Đạt khi:** TV5 ghép được dự đoán CNN với nhãn thật theo `label_id` và tính metric; người khác chạy lại được từ mã/cấu hình đã lưu.

### TV5 – Đánh giá, báo cáo và thuyết trình

1. Trước khi có kết quả, chốt bảng trong `reports/RESULTS_TEMPLATE.md`: KL là metric chính, macro-F1/confusion matrix là phụ; ghi rõ số bệnh nhân/đoạn và fold cho từng hàng.
2. Nhận file dự đoán TV1/TV4, kiểm tra `label_id` duy nhất, cùng tập đánh giá và sáu xác suất hợp lệ. So sánh baseline, CNN và prior trên **cùng các mẫu**; nếu tập con khác nhau, ghi rõ và không so trực tiếp.
3. Tạo confusion matrix sáu lớp, bảng hiệu năng từng lớp, biểu đồ theo mức đồng thuận chuyên gia. Chọn 2–3 trường hợp sai; nhờ TV1/TV2 rà diễn giải sinh lý thần kinh.
4. Viết báo cáo theo `docs/REPORT_OUTLINE.md` và slide; điền nguồn dữ liệu, trích dẫn, phiên bản thư viện, seed, phần dữ liệu đã dùng, giới hạn, thời gian train và đóng góp từng người. Ngày 14 chạy lại lệnh chính theo README trên môi trường sạch.

**Đạt khi:** bảng số liệu khớp file dự đoán, hình có chú thích/mẫu số, báo cáo không gọi sáu mẫu EEG là sáu bệnh và người khác có thể tái lập quy trình.

**Luồng bàn giao:** TV1 cung cấp fold và dữ liệu mẫu cho TV3/TV4; TV2 quyết định kiến trúc với TV4; TV3 cung cấp batch và mục tiêu huấn luyện cho TV4; TV4 gửi dự đoán và log cho TV5. TV5 kiểm tra tất cả mô hình dùng cùng fold và khóa test. TV2/TV3 cùng nghiên cứu từ ngày 1, không đợi TV1 hoàn thành toàn bộ EDA.

## Lịch 15 ngày

| Ngày | Ngày tháng | Mốc chung |
|---|---|---|
| 1 | 24/11 | Phân người; TV1 kiểm tra quyền dữ liệu/Kaggle; TV2 lập danh sách mô hình; TV3 đọc schema spectrogram; TV4 chuẩn bị môi trường; TV5 đọc giao thức. |
| 2 | 25/11 | TV1 chạy audit/fold trên metadata; TV2/TV3 tìm nguồn và kiểm tra một mẫu; TV4 dựng bộ khung train; TV5 chốt bảng metric. |
| 3 | 26/11 | Khóa seed 42, fold 0 test, fold 1 validation, fold 2–4 train, sáu cột xác suất và KL chính. TV1 bàn giao fold. |
| 4 | 27/11 | TV2 chọn một CNN chính; TV3 chốt cửa sổ spectrogram/loss và giao diện dataloader; TV4 bắt đầu lắp mô hình. |
| 5 | 28/11 | TV1 vẽ EDA và chạy baseline; TV3 smoke test một batch; TV4 chạy forward/backward trên batch nhỏ. |
| 6 | 29/11 | TV1 bàn giao baseline validation và hình; TV3 bàn giao dataloader; TV2 rà cách diễn giải sáu nhãn. |
| 7 | 30/11 | TV4 train CNN trên tập con đã ghi rõ quy tắc chọn; TV5 kiểm tra số mẫu và định dạng dự đoán. |
| 8 | 01/12 | TV4 train trên toàn bộ hoặc tập con cố định theo tài nguyên; TV2/TV3 hỗ trợ sửa kiến trúc/tiền xử lý. |
| 9 | 02/12 | So sánh baseline và CNN trên validation; TV1/TV5 phân tích lớp yếu và mức bất đồng chuyên gia. |
| 10 | 03/12 | TV4 thử tối đa 1–2 điều chỉnh đã xác định trước; nếu khả thi thử nhãn cứng so với nhãn phiếu. |
| 11 | 04/12 | Khóa mô hình, tiền xử lý, seed và epoch bằng validation; không tiếp tục chọn cấu hình dựa trên test. |
| 12 | 05/12 | Fit lại trên fold 1–4 và mở fold 0 một lần; TV5 chốt bảng test và chọn ca phân tích lỗi. |
| 13 | 06/12 | Tích hợp code, điền báo cáo/slide nháp, rà nguồn và đóng góp từng người. |
| 14 | 07/12 | Chạy lại các bước theo README trên Kaggle hoặc máy khác; sửa lỗi tái lập, tập thuyết trình. |
| 15 | 08/12 | Chốt repo, báo cáo, slide và bản trình diễn. |

## Quy tắc thực nghiệm

- TV2/TV3 có thể khảo sát nhiều phương án, nhưng chỉ triển khai **một 2D CNN chính** trước; thêm mô hình thứ ba nếu baseline và CNN đã chạy ổn.
- Mọi thử nghiệm dùng chung `patient_id` split. Chỉ dùng fold 1 để chọn mô hình; fold 0 mở sau ngày 11.
- Không đẩy EEG thô, checkpoint hoặc khóa Kaggle lên GitHub. Chỉ đưa mã, cấu hình, bảng kết quả và hình được phép chia sẻ.
- Báo cáo nói rõ đây là phân loại **sáu mẫu hoạt động EEG**, không phải chẩn đoán sáu bệnh.
