# Kế hoạch 5 người trong 15 ngày

**Thời gian:** 24/11–08/12/2026, tính cả hai đầu. Điền tên nhóm vào TV1–TV5. Mỗi người có đầu ra rõ ràng và ít nhất một người khác kiểm tra trước khi gộp vào `main`.

## Điểm xuất phát

Nhánh `kmnt` đã có script kiểm kê và vẽ metadata, chia fold theo bệnh nhân, trích đặc trưng EEG, huấn luyện baseline logistic regression và tính KL/F1/confusion matrix. Các phần này mới được kiểm thử bằng dữ liệu tổng hợp, **chưa chạy trên HMS thật**. Nhóm dùng Kaggle Notebook để gắn dữ liệu cuộc thi và chạy thí nghiệm nếu máy cá nhân không đủ tài nguyên.

## Phân công

| Người | Trách nhiệm chính | Đầu ra và hạn |
|---|---|---|
| **TV1 – Dữ liệu, EDA, baseline** | Làm gọn ba phần chuẩn bị: gắn dữ liệu HMS trên Kaggle, chạy audit/fold, kiểm tra offset và rò rỉ; vẽ phân bố nhãn/phiếu và vài ví dụ EEG; chạy baseline có sẵn trên validation. Rà thuật ngữ sáu mẫu để giải thích hình. | Điền `docs/data_audit.md`, `docs/neuroscience_background.md`; 3–5 hình có chú thích; bảng KL/F1 của baseline và prior. Audit + fold **ngày 3**, baseline + hình **ngày 6**. |
| **TV2 – Nghiên cứu kiến trúc mô hình** | Đọc tài liệu về phân loại mẫu EEG; so sánh 1D CNN trên EEG thô với 2D CNN trên spectrogram theo chất lượng đầu vào, khả năng giải thích, thời gian train và độ khó. Chọn **một CNN chính** đủ khả thi trong 15 ngày; đề xuất kiến trúc nhỏ và thông số ban đầu. | `docs/MODEL_SELECTION.md`: bảng so sánh 2–3 phương án, 2–4 nguồn chính, sơ đồ kiến trúc được chọn, ước lượng tài nguyên và tiêu chí thành công. Chốt **ngày 4**; hỗ trợ TV4 sửa mô hình đến ngày 10. |
| **TV3 – Nghiên cứu đầu vào và nhãn cho mô hình** | Khảo sát `train_spectrograms/`, `spectrogram_label_offset_seconds`, kích thước mẫu và cách cắt cửa sổ; chuẩn bị dataloader dùng đúng fold của TV1. So sánh loss cho nhãn consensus và phân bố phiếu; kiểm tra batch, NaN và thứ tự sáu lớp. | `docs/SPECTROGRAM_PROTOCOL.md`, dataloader và smoke test 1 batch, định dạng dự đoán `label_id` + sáu xác suất. Giao diện dữ liệu **ngày 4**, dữ liệu chạy được **ngày 6**; hỗ trợ TV4 đến ngày 10. |
| **TV4 – Huấn luyện mô hình chính** | Dựa trên quyết định của TV2 và dataloader TV3 để triển khai/train CNN trên Kaggle; theo dõi train/validation loss, lưu seed/checkpoint; xuất dự đoán validation. Nếu còn thời gian, đối chiếu nhãn cứng và nhãn phiếu trên cùng kiến trúc. | Mã train/infer, cấu hình, log, dự đoán validation, checkpoint cục bộ và bảng thử nghiệm. Chạy đầu tiên **ngày 7**, chốt cấu hình **ngày 11**. |
| **TV5 – Đánh giá và báo cáo** | Khóa giao thức và mẫu bảng kết quả; so sánh baseline với CNN trên cùng bệnh nhân/fold; phân tích confusion matrix, mức đồng thuận và 2–3 trường hợp sai; ghép báo cáo/slide, rà khả năng chạy lại. | Điền `reports/RESULTS_TEMPLATE.md`, báo cáo 10–15 trang, slide 10–12 trang, bảng đóng góp. Giao thức **ngày 3**, nháp **ngày 13**, hoàn tất **ngày 15**. |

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

- TV2/TV3 có thể khảo sát nhiều phương án, nhưng chỉ triển khai **một CNN chính** trước; thêm mô hình thứ ba nếu hai mô hình bắt buộc đã chạy ổn.
- Mọi thử nghiệm dùng chung `patient_id` split. Chỉ dùng fold 1 để chọn mô hình; fold 0 mở sau ngày 11.
- Không đẩy EEG thô, checkpoint hoặc khóa Kaggle lên GitHub. Chỉ đưa mã, cấu hình, bảng kết quả và hình được phép chia sẻ.
- Báo cáo nói rõ đây là phân loại **sáu mẫu hoạt động EEG**, không phải chẩn đoán sáu bệnh.
