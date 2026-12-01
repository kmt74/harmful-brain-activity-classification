# Kiểm chứng notebook chung

## Hoàn thiện log và nạp trọng số — 01/12/2026

- Bộ kiểm thử vẫn **25 passed**, bổ sung đối chiếu toàn bộ dự đoán validation sau khi nạp `best.pt`, bắt checksum trọng số bị hỏng, bảo toàn kết quả resume và phục hồi export bị ghi dở từ `last.pt`.
- Kiểm tra tình huống phiên bị dừng cưỡng bức để lại status `running`/manifest cũ: checkpoint atomic được khôi phục, không train thêm khi run đã xong. Ghi nhận sự kiện khôi phục và lỗi trong `events.jsonl`/`run.log`.
- Notebook kiểm tra HMS thật: `runs/tien_logs_v2_real_smoke`, **PASS 28 cell**, không train hoặc đọc test.
- Notebook train tổng hợp: `runs/tien_logs_final_synthetic_train`, **PASS 28 cell**; từng batch có log loss/lr/gradient norm; đầy đủ history, trạng thái, trọng số, config và báo cáo. Model mới từ `best.pt` cho dự đoán khớp CSV validation trong sai số FP32 được ghi ở `reload_verification.json`.
- Giải nén ZIP do notebook tạo, đối chiếu SHA-256 của mọi file với `bundle_manifest.json` và checksum ZIP; chạy `reload_weights.py` từ bộ giải nén trên tensor đã chuẩn hóa, xác nhận dự đoán hữu hạn/tổng xác suất bằng 1. Không cần import repo để nạp model xuất ra.
- Notebook chỉ nạp/đánh giá lại: `runs/tien_logs_final_synthetic_reload`, **PASS 28 cell**, sao chép run cũ và xác nhận `last.pt`/history không đổi, không train thêm hoặc đọc test.
- Notebook resume từ output cũ: `runs/tien_logs_final_synthetic_resume`, **PASS 28 cell**; run hoàn tất được nhận diện đúng, không tăng epoch hoặc thay `last.pt`/history. Trường hợp ngắt giữa train đã được kiểm tra riêng trong pytest với hai epoch và đối chiếu trọng số/predictions.
- Kiểm tra CPU; chưa kiểm tra CUDA hoặc train đầy đủ HMS trên GPU. Các output tổng hợp bị bỏ qua bởi Git, không đưa vào bảng kết quả môn học. Split, preprocessing, loss và ngân sách train chính thức giữ nguyên.

## Notebook Small CNN của Tiến — 01/12/2026

- `python -m pytest -q`: **25 passed**. Kiểm tra forward/backward, lưu/nạp model và resume sau khi bị ngắt: trọng số, history và validation predictions khớp chính xác với chạy liền mạch trên CPU. Từ chối resume khác seed, chạy lại run hoàn tất không train thêm.
- `python scripts/check_tien_notebook.py --mode real-smoke --data-root D:/Datasets/hms-harmful-brain-activity-classification --output runs/tien_real_smoke`: **PASS**, 28 cell trong kernel riêng; khôi phục split chính thức, đọc batch HMS thật, Small CNN 24.230 tham số forward/KL/backward hữu hạn. Không train model hoặc mở test.
- `python scripts/check_tien_notebook.py --mode synthetic-train --output runs/tien_synthetic_train`: **PASS**, 28 cell; một epoch fixture tổng hợp trong bản QA riêng, xuất checkpoint, validation predictions, summary/per-class/confusion matrix/learning curve, báo cáo và ZIP. Không thay ngân sách hoặc bỏ chặn demo trong notebook phát hành. Hình confusion matrix đã được mở kiểm tra.
- Bản phát hành `01_tien_small_cnn.ipynb` không lưu output QA, giữ dữ liệu thật/GPU/train bật và final/test tắt. Chưa train đầy đủ HMS trên GPU hoặc có số liệu đánh giá model HMS; Tiến thực hiện bước này trên Kaggle.
- QA artifacts chỉ nằm trong `runs/` bị Git bỏ qua, không dùng làm số liệu báo cáo môn học. Thay đổi helper chung chỉ thêm checkpoint/resume, worker và log; giữ nguyên PROTOCOL, mapping, preprocessing và loss.

Ngày kiểm tra 30/11/2026. Môi trường cục bộ Windows, Python 3.12.7, torch 2.15.0 CPU.

## V3 kiểm chứng trên dữ liệu HMS thật

- ZIP 19.762.787.900 byte được giải nén sang ổ D; đọc toàn bộ entry qua ZipFile không lỗi CRC. Archive SHA-256 trong data_provenance.json.
- Metadata có 106.800 dòng, 1.950 bệnh nhân, 17.089 EEG ID, 11.138 spectrogram ID; không thiếu metadata/label_id trùng.
- Split v3 cố định: train 85.405/1.561 bệnh nhân, validation 10.677/194, test 10.718/195. Sáu lớp đủ ở cả ba phần; không giao patient/eeg/spectrogram ID giữa fold.
- `python -m pytest -q`: **21 passed**, bao gồm khôi phục split nhúng, checksum sai, tái sử dụng split và ranh giới train/final/test.
- Full signal audit: **106.800 cửa sổ**, **0 lỗi cấu trúc**, **0 cửa sổ có kênh toàn lỗi/hằng**, khoảng 651 giây với 4 CPU workers. Không fit model hoặc tính metric test.
- `python scripts/check_shared_notebook.py --data-root D:/Datasets/hms-harmful-brain-activity-classification --output runs/shared_notebook_hms_verified`: **PASS**, 28 cell / 15 code cell trong kernel riêng. Notebook khôi phục split nhúng và đối chiếu metadata/audit chung, tạo batch thật, kiểm tra loss, đánh giá prior trên validation. Không train backbone/test.
- Notebook cũng chạy hết trên fixture tổng hợp ở `runs/shared_notebook_qa_v3_synthetic`.
- Hình phân phối và ví dụ spectrogram train từ lần chạy thật đã được mở, kiểm tra trực quan. File notebook phát hành không lưu output tổng hợp.
- Bản đồ split được pin SHA-256 và nhúng trực tiếp trong notebook; người chạy chỉ cần Add Input competition, không cần GitHub access hoặc dataset split riêng.

Chưa triển khai/huấn luyện năm backbone, đo GPU hoặc đánh giá model trên test; cell đánh giá cuối ghi not_run đúng trạng thái.
Các phần dưới lưu lịch sử kiểm chứng v2/v1 trước khi có dữ liệu thật.

## Cập nhật giao thức v2 giữ 10 phần trăm test

- Chuyển sang 10 fold theo bệnh nhân: folds 2–9 train, fold 1 validation, fold 0 test, mục tiêu 80/10/10.
- `python -m pytest -q`: **20 passed**, gồm kiểm tra tỷ lệ 80/10/10 trên fixture đều, rò rỉ ID và export đánh giá cho validation/test.
- `python scripts/check_shared_notebook.py --output runs/shared_notebook_qa_v2`: **PASS**, 27 cell, 14 code cell chạy hết.
- Fixture tổng hợp có 180 đoạn của 30 bệnh nhân, mỗi bệnh nhân đủ sáu lớp để kiểm tra giao thức 10 fold trên dữ liệu nhỏ. Không có giá trị đo lường khả năng phân loại HMS.
- Cell cuối luôn có tag `final-evaluation`, xuất status `not_run` khi chưa train. Export sau train có summary, per-class metrics, confusion matrix CSV/PNG và learning curve; test chỉ báo từ dự đoán đã được mở khóa trước đó.
- Không chia dữ liệu thật. `CREATE_SPLIT=False` mặc định; thư mục split v2 và manifest khác bản v1, không ghi đè bản cũ.

Phần dưới lưu bằng chứng lần chuẩn bị v1 trước khi nhóm đổi tỷ lệ test.

## Đã kiểm tra

- `python -m pytest -q`: **20 passed**. Bao gồm test scaffold gốc, preprocessing của nhánh TV3 và các test giao thức mới.
- Split bệnh nhân độc lập; nạp lại không đổi khi đảo thứ tự metadata; nhập fold có sẵn; phát hiện ID/nhãn/offset/phiếu sai và mapping rò rỉ.
- Bắt lỗi checksum, thiếu checksum pin của thành viên và metadata thay đổi; không ghi đè mapping đã đóng băng.
- Batch `(B,4,100,300)` và soft target khớp `label_id`; KL có gradient hữu hạn; gradient Soft CE bằng gradient KL.
- Train development một epoch bằng model tuyến tính nhỏ trên đầu vào tổng hợp. Thay nhãn test không làm đổi validation predictions.
- API từ chối test khi chưa mở khóa, từ chối checkpoint development cho test, yêu cầu số epoch final và chặn mở test lần hai trong cùng run.
- Fit final một epoch và kiểm tra đầu ra test **chỉ trên fixture tổng hợp** để xác nhận nhánh mã. Không phải kết quả HMS.
- `python scripts/check_shared_notebook.py`: **PASS**, 25 cell, 13 code cell được thực thi trong kernel riêng và thư mục không chứa repo. Không clone/import package của dự án để notebook chạy.
- Notebook chạy toàn bộ đường chuẩn bị, audit mẫu, hình, batch/loss/prior trên 180 đoạn tổng hợp của 90 bệnh nhân. Đường chạy notebook giữ `RUN_TRAIN=False`, `RUN_FINAL=False` và không đánh giá test.
- Hai hình được mở và kiểm tra trực quan. Bản notebook bàn giao không lưu output tổng hợp, giữ `DEMO_MODE=False` và yêu cầu gắn HMS thật.
- `git diff --check`: không có lỗi khoảng trắng.

Các cảnh báo thư viện matplotlib/SciPy là deprecation; cảnh báo chênh phân phối xuất hiện đúng trên fixture nhỏ. Chúng không phải metric dữ liệu HMS.

## Chưa kiểm tra

Chưa có train.csv/Parquet HMS thật trong checkout. Chưa tạo split thật, chưa audit toàn bộ HMS, chưa triển khai hay train năm backbone, chưa đánh giá KL/F1 thật và chưa đo GPU. Chưa xác minh weights/nguồn tiền huấn luyện của các mô hình mở rộng trong báo cáo khảo sát.

## Lệnh chạy lại

```powershell
python -m pip install -e '.[dev,deep]'
python -m pip install nbformat nbclient ipykernel
python -m pytest -q
python scripts/check_shared_notebook.py
```

Đầu ra QA nằm trong `runs/shared_notebook_qa/`, bị Git bỏ qua. Không dùng các CSV/hình QA làm số liệu BTL.
