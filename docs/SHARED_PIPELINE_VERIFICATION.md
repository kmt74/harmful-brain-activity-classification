# Kiểm chứng notebook chung

## Kiểm chứng phân phối và v5 — 03/12/2026

- Đọc trực tiếp **106.800 cửa sổ / 11.138 file**, trích 48 đặc trưng và hash raw đã mask/tensor float32 đúng preprocessing. Không có exact duplicate group trong cả hai loại hash; không khẳng định loại trừ near-duplicate hoặc mọi lỗi danh tính. Feature cache SHA `3f890cbd9d266427b8f7c5d5df2723a2a1ff74a1f4ce51eca652f9947c2b1bb4`, ở runs/ không commit; aggregate certificate/report được commit.
- V4 còn lệch annotation conditional và số đoạn/bệnh nhân. Đã thử MILP với các ràng buộc chặt hơn; một số lần hết ngân sách/chưa có nghiệm, không diễn giải là bất khả thi. Sau đó dùng metadata patient-swap làm warm start, nới hai ràng buộc phụ về số bệnh nhân/lớp và strata độ dài, giữ các ngưỡng nghiệm thu từng cặp. HiGHS 1.16.0 tìm nghiệm hợp lệ trong 153,734 giây. Không xem điểm model test để chọn mapping; chi tiết nằm trong docs/NEXT_STEPS_V5.md.
- V5: train **85.410/1.560 bệnh nhân**, val **10.733/195**, test **10.657/195**. Test 9,978%; mọi nhóm patient/EEG/spectrogram nguyên vẹn. Mapping SHA `097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c`.
- PASS **63 tiêu chí metadata** giữa ba cặp tập: max gap tỷ lệ lớp 0,631 điểm phần trăm, soft means 0,539, mean agreement 0,600; annotation conditional 3,694; conditional soft targets 4,141. Lớp holdout có N hiệu dụng theo trọng số đoạn ít nhất 11,055; top-1 cao nhất 20,645%. Đây là kiểm chứng các đại lượng hữu hạn, không phải chứng minh P(X,Y) bằng nhau.
- Chẩn đoán trên train/val (không model test): patient-level 5-fold OOF domain AUC v5 linear 0,4624, nonlinear 0,4937; CI trong JSON. Probe softmax tuyến tính fixed budget cho val KL 1,2009 so prior 1,3734, patient-bootstrap Δ CI95 [-0,2911;-0,0566]; hết budget 150 vòng chưa đạt tiêu chí hội tụ nên không gọi đây là optimum. Ridge và mọi split cũ đều được báo, không loại kết quả xấu. Không phải kết quả backbone chính.
- Tất cả 48 đặc trưng được so cả theo đoạn và theo trung vị bệnh nhân, trong từng lớp. V5 vẫn có max |SMD| 0,7155; 300 phép gán ngẫu nhiên nguyên bệnh nhân cho tham chiếu biến thiên có median max |SMD| 0,7481 và khoảng tham chiếu 0,5156–1,0947. Đây không phải p-value vì thiết kế thực tế có ràng buộc. Không che những khác biệt hoặc khẳng định mọi tín hiệu cùng phân phối.
- `pytest -q`: **30 passed**. Notebook v5 PASS **30 cell** trên batch HMS thật (không train), và PASS 30 cell với một epoch synthetic, kiểm tra nạp best.pt, report/log/ZIP/checksum. Artifact và source nội bộ chỉ chứa output QA dưới runs/. Bản phát hành không có output QA.
- Archive v3/v4 được giữ để đọc run cũ. V5 phải train mới; chưa train toàn bộ HMS/GPU hoặc chấm model trên test v5. Xem [báo cáo đầy đủ](../reports/split_distribution_20261203/REPORT_VI.md).

## Split v4 và inference Kaggle — 01/12/2026

- 25 bài kiểm thử hiện có qua trên giao thức v4; ba bài bổ sung qua cho tính bất biến khi đảo metadata, bảo toàn mapping v3, phát hiện một bệnh nhân chi phối dù histogram lớp không đổi, và inference không cần nhãn từ trọng số v3/v4. Tổng **28 kiểm thử qua** ở hai lượt chạy.
- V4: 85.440 train / 10.680 val / 10.680 test; 1.560 / 195 / 195 bệnh nhân; không giao patient/eeg/spectrogram ID. GPD test có 26 bệnh nhân, top-1 32,4%; validation 18 bệnh nhân, top-1 28,5%. Xem patient_coverage_audit.csv, không gọi số đoạn là số mẫu độc lập.
- Audit chất lượng: đã bắt đầu đọc lại 38.807 cửa sổ, sau đó dừng tác vụ khi tìm lại source cache đủ 106.800 cửa sổ tại ổ dữ liệu. Xác minh hash cache đúng certificate v3, toàn bộ ID và metadata khớp, preprocessing không đổi, 11.138 file tham chiếu tồn tại/mtime không mới hơn source audit; tổng hợp lại chính xác theo split mới bằng scripts/reuse_signal_audit.py. V4 certificate ghi đầy đủ cách tái sử dụng và hash nguồn; không diễn giải elapsed 11,64 giây là thời gian đọc lại toàn bộ tín hiệu.
- Notebook inference độc lập: PASS 9 cell trên mẫu test công khai của HMS, dùng trọng số ngẫu nhiên được đánh dấu software_test_only; tạo đúng ID và sáu xác suất tổng 1. Không gửi bài Kaggle và không có điểm test/model thật từ lần QA.
- Notebook train v4: PASS 29 cell trên batch HMS thật ở chế độ smoke (runs/tien_v4_real_smoke), và PASS 29 cell với một epoch train tổng hợp (runs/tien_v4_synthetic_train), nạp lại best.pt/kiểm tra toàn bộ validation, xuất logs/report/ZIP/checksum. Bản phát hành không chứa output QA.
- Notebook resume v4: PASS 29 cell (runs/tien_v4_synthetic_resume), nạp run hoàn tất và giữ last.pt/history nguyên vẹn; xuất lại bộ kết quả hợp lệ. Kiểm tra release xác nhận ba notebook không có output QA và hai notebook archive v3 khớp từng byte với commit 5acd0a1.
- V3 notebook được giữ nguyên trong notebooks/archive/ để resume run cũ. V4 source đổi protocol/output namespace, từ chối checkpoint cũ khi train/đánh giá nội bộ. Inference Kaggle chỉ nạp model, hỗ trợ preprocessing tương thích của cả v3/v4, không thay split hoặc trọng số.
- Chưa train model v4 trên toàn bộ HMS/GPU, chưa mở test nội bộ v4, chưa xác nhận quyền nộp/điểm chấm Kaggle của tài khoản người dùng.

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
