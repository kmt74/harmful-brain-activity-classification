**Đợt 2 sau baseline:** xem [kế hoạch chạy và phân công mới](PHASE2_EXECUTION_PLAN.md). Giữ nguyên năm baseline đã hoàn thành; Tiến phụ trách B3-KL/EDA, Nhương CNN–Squeezeformer, Thảo CWT-B3, Mạnh EEG-to-image, Kiên tổng hợp/ensemble/CV với chủ model. Tất cả đợt 2 dùng KL thuần.

> **Kế hoạch mới v7:** giữ nguyên 5 người/model; development val theo bệnh nhân rồi full fit đủ 106.800 dòng và nộp test ẩn. [Giao thức v7](COMPETITION_V7.md) thay các quy ước giữ test nội bộ v6 bên dưới.

> **Cách chạy cho cả nhóm:** file thành viên mới mặc định MODE="all" để nối hai lượt train trong một lần Run All; file submit_ready.ipynb sinh sẵn dành cho phiên nộp chỉ suy luận. Đọc [hướng dẫn đầy đủ](KAGGLE_SETUP.md).

> **Loss chung đã cập nhật:** v6-hybrid KL/Hard CE/Focal có gate; validation KL thuần, patience 4. Đọc [công thức và giới hạn](HYBRID_LOSS.md); không tự thay loss riêng cho một backbone.

> **Lịch sử v6, đã được thay bằng v7 phía trên:** split v6 90/5/5 và vai trò/mốc ban đầu bên dưới chỉ để tra cứu run cũ. Kế hoạch hiện hành không giữ test nội bộ.

# Kế hoạch 5 người trong 15 ngày

> **Cập nhật 30/11/2026:** yêu cầu mới là **mỗi người chạy một backbone** trên cùng preprocessing/loss/split.
> Phân công hiện hành: **Tiến — Small CNN** + split/prior; **Nhương — ResNet-18**; **Thảo — EfficientNet-B0**;
> **Split hiện hành v3 đã khóa:** train 85.405, validation 10.677, test 10.718; fold 2–9 / 1 / 0 theo bệnh nhân.
> Notebook nhúng mapping/hash, chỉ cần join/add competition data theo KAGGLE_SETUP.md. Cuối mỗi notebook giữ cell đánh giá chung.
> **Mạnh — EfficientNetV2-B3**; **Kiên — ConvNeXt-Tiny** + tổng hợp metric. Cả năm bàn giao model/config/log/predictions.
> Dùng [notebook chung](../notebooks/00_shared_hms_pipeline.ipynb) và [giao thức mới](SHARED_PIPELINE_REVIEW.md).
> Phần kế hoạch phía dưới giữ để tham khảo lịch sử, không còn giới hạn nhóm vào một CNN chính.

**Quy đổi mã thành viên trong checklist lịch sử:** TV1 = Tiến, TV2 = Nhương, TV3 = Thảo, TV4 = Mạnh, TV5 = Kiên.

**Thời gian dự kiến:** 24/11–08/12/2026, tính cả hai đầu. Ngày 1–15 là mốc tương đối nếu đổi ngày bắt đầu. Mỗi người có đầu ra rõ ràng và ít nhất một người khác kiểm tra trước khi gộp vào `main`.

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

## Tài liệu nên đọc của từng người

Danh mục có giải thích và link gốc tại [REFERENCES.md](REFERENCES.md). Các notebook dưới đây là nguồn tham khảo, **chưa được nhóm chạy lại**; kết quả của tác giả không phải kết quả BTL. Tên notebook có điểm LB được giữ theo tên gốc.

| Người | Thứ tự đọc | Sau khi đọc phải chốt được |
|---|---|---|
| **TV1** | [HMS Data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) → [EDA – Gunes Evitan](https://www.kaggle.com/code/gunesevitan/hms-harmful-brain-activity-classification-eda) → [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) | Bảng kiểm kê, cách chia theo bệnh nhân, hình EDA và tập ID dùng chung. Xem [nguồn TV1](REFERENCES.md#tv1). |
| **TV2** | [EfficientNet Starter – Chris Deotte](https://www.kaggle.com/code/cdeotte/efficientnetb0-starter-lb-0-43) → [WaveNet Starter](https://www.kaggle.com/code/cdeotte/wavenet-starter-lb-0-52) → [bài SPaRCNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10136013/) | Một kiến trúc 2D CNN, lý do chọn, shape, số tham số và mã model. Xem [nguồn TV2](REFERENCES.md#tv2). |
| **TV3** | [HMS Data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) → [How To Make Spectrogram from EEG](https://www.kaggle.com/code/cdeotte/how-to-make-spectrogram-from-eeg) → [PyTorch Dataset/DataLoader](https://docs.pytorch.org/tutorials/beginner/basics/data_tutorial.html) | Offset/cửa sổ, cách chuẩn hóa và loader. Ưu tiên spectrogram có sẵn; tự tạo từ EEG là mở rộng. Xem [nguồn TV3](REFERENCES.md#tv3). |
| **TV4** | EfficientNet Starter ở trên → [PyTorch checkpoint](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) → [mã giải hạng 15](https://github.com/brendanartley/HMS-Competition) | Train/validation loop, lưu model và infer tái lập. Xem [nguồn TV4](REFERENCES.md#tv4). |
| **TV5** | [HMS Evaluation](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview) → [classification_report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html) → [ConfusionMatrixDisplay](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ConfusionMatrixDisplay.html) → ACNS/SPaRCNet trong danh mục nguồn | Metric, bảng so sánh, hình và diễn giải có dẫn nguồn. Xem [nguồn TV5](REFERENCES.md#tv5). |

## Test nội bộ và quy ước chung

**Test BTL được tự giữ lại từ `train.csv` có nhãn**, bằng `scripts/make_folds.py`. Những dòng có `fold == 0` trong `data/processed/train_folds.csv` là test nội bộ; EEG/spectrogram vẫn nằm trong thư mục gốc. Ghép fold với metadata theo `label_id`; không cần tải bộ test Kaggle riêng để tự tính metric.

| Giai đoạn | Dữ liệu fit | Đánh giá | Mục đích |
|---|---|---|---|
| Thử nghiệm | Fold 2–4 | Fold 1 validation | Chọn mô hình, preprocessing, learning rate và epoch |
| Kết quả cuối | Fit lại trên fold 1–4 | Fold 0 test | Đánh giá sau khi khóa phương pháp |

- Dùng `StratifiedGroupKFold(5, shuffle=True, random_state=42)`, nhóm theo `patient_id`. Số dòng từng fold có thể khác nhau; ghi số thực tế, không mặc định chính xác 60/20/20.
- TV1 tạo fold một lần và bàn giao đúng phiên bản. Nếu dùng tập con, khóa danh sách ID trước khi so sánh; baseline/CNN phải dùng cùng tập đánh giá.
- Target `q` là sáu số phiếu chia tổng phiếu; đầu ra `p` là softmax của sáu logits. Cả hai theo thứ tự `VOTE_COLUMNS`.
- Soft cross-entropy dùng để train; số loss đó không phải KL. TV5 tính KL riêng từ `q` và `p` bằng cùng helper cho mọi mô hình.
- Epoch cho lần fit cuối lấy từ validation đã chốt, không early stopping bằng fold 0. Fit lại các thống kê chuẩn hóa trên fold 1–4 ở giai đoạn cuối.

## Checklist cụ thể và tiêu chí bàn giao

Các bước bên dưới giải thích cách làm. Checklist có mã task, ngày và file bàn giao ở phần tiếp theo dùng để cập nhật tiến độ. Các file mới được đề xuất là **đầu ra cần tạo**, không phải tính năng đã hoàn thiện.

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

## Bảng task để từng người cập nhật

Đánh dấu hoàn thành khi có file hoặc link notebook version/output để người kiểm tra mở được. Không cần tạo issue. Hướng dẫn đặt notebook: [notebooks/README.md](../notebooks/README.md). Mỗi người viết phần báo cáo về công việc mình làm; TV5 tổng hợp.

### TV1 – Các mốc phải hoàn thành

- [ ] **TV1.1 / ngày 1–2:** tạo `notebooks/01_data_eda_baseline.ipynb`; chạy audit có sẵn và điền [data_audit.md](data_audit.md), gồm nguồn/ngày dữ liệu, đường dẫn, số bệnh nhân/EEG/đoạn, thiếu dữ liệu và lỗi file.
- [ ] **TV1.2 / ngày 3:** tạo `train_folds.csv`; giao link output Kaggle và seed cho TV3/TV4/TV5, kiểm tra không trùng bệnh nhân và thống kê số mẫu/lớp từng fold. **TV3 kiểm tra.**
- [ ] **TV1.3 / ngày 4–5:** tạo 3–5 hình có chú thích: phân bố lớp, số phiếu, đồng thuận, EEG/spectrogram từ train. Trích đặc trưng thử 100 dòng để kiểm tra, sau đó chạy phạm vi dữ liệu đã chốt; ghi ID/số mẫu thành công và thời gian.
- [ ] **TV1.4 / ngày 6:** giao `runs/baseline/metrics_val.json`, `predictions_val.csv`, hình và notebook chạy baseline/prior. **TV5 kiểm tra ID/metric.**
- [ ] **TV1.5 / ngày 6–10:** điền [neuroscience_background.md](neuroscience_background.md), viết phần Dữ liệu và Baseline của báo cáo; nhờ TV2 rà thuật ngữ và giải thích PSD/band power.
- [ ] **TV1.6 / ngày 12:** sau khi khóa phương pháp, chạy baseline `--split test --unlock-test`; fit lại fold 1–4 và giao kết quả fold 0 cho TV5.

### TV2 – Các mốc phải hoàn thành

- [ ] **TV2.1 / ngày 1–2:** ghi đầu vào, kiến trúc, nhãn/loss, split và giới hạn của từng nguồn vào [MODEL_SELECTION.md](MODEL_SELECTION.md), kèm URL và phiên bản notebook tham khảo.
- [ ] **TV2.2 / ngày 3:** so sánh 1D CNN/WaveNet tham chiếu, CNN 2D nhỏ và EfficientNet-B0; đề xuất một model chính. Gợi ý cơ bản: ba khối Conv/activation/pooling, global pooling và Linear ra 6 lớp; hoặc EfficientNet nếu tài nguyên cho phép. Đây là gợi ý để kiểm tra, chưa phải kết luận thực nghiệm.
- [ ] **TV2.3 / ngày 4:** thống nhất `(C,F,T)` với TV3; tạo `src/hms_eeg/spectrogram_model.py` có đầu vào `(B,C,F,T)` và đầu ra logits `(B,6)`. Nếu dùng pretrained, ghi nguồn weights và cách khớp số kênh/chuẩn hóa.
- [ ] **TV2.4 / ngày 4:** tạo `notebooks/02_model_research.ipynb`, chạy tensor giả với các batch size khác nhau; in shape và số tham số, giao model + thông số gợi ý cho TV4. **TV4 kiểm tra forward.**
- [ ] **TV2.5 / ngày 5–10:** hỗ trợ sửa shape/OOM, vẽ sơ đồ mạng, viết phần Phương pháp và nghiên cứu liên quan; chỉ mở rộng kiến trúc sau khi model đầu đã train được.
- [ ] **TV2.6 / ngày 11–13:** cùng TV1/TV5 giải thích 2–3 lỗi; dẫn ACNS/bài báo cho diễn giải thần kinh, phân biệt quan sát trên dữ liệu với giả thuyết.

### TV3 – Các mốc phải hoàn thành

- [ ] **TV3.1 / ngày 1–3:** tạo `notebooks/03_spectrogram_dataset.ipynb`; in schema/shape/giá trị thiếu của vài Parquet; vẽ cửa sổ theo offset. Điền [SPECTROGRAM_PROTOCOL.md](SPECTROGRAM_PROTOCOL.md).
- [ ] **TV3.2 / ngày 4:** chốt shape, thứ tự vùng/kênh, crop/padding và preprocessing với TV2. Ghi cách NaN/clipping/log/chuẩn hóa, nguồn thống kê và xử lý offset thiếu/hỏng.
- [ ] **TV3.3 / ngày 4–5:** tạo `src/hms_eeg/spectrogram_dataset.py`; API trả `inputs`, `target_probs`, `consensus`, `label_id`. Dùng helper `normalized_votes` và file fold TV1; validation không augmentation, giữ ID để ghép kết quả.
- [ ] **TV3.4 / ngày 6:** giao batch hữu hạn, shape/dtype đúng, target không âm/tổng bằng 1; cùng TV4 chạy forward/loss/backward qua model TV2. Ghi số mẫu bị loại và cách nhận loader. **TV4 kiểm tra batch thật.**
- [ ] **TV3.5 / ngày 7–10:** hỗ trợ tốc độ đọc/cache; khi đổi preprocessing báo TV4, ghi run nào cần chạy lại. Viết phần Tiền xử lý và Nhãn.
- [ ] **TV3.6 / ngày 14:** thử load checkpoint và infer từ hướng dẫn TV4 trên phiên làm việc mới; báo lỗi tái lập và xác nhận bản đã sửa.

### TV4 – Các mốc phải hoàn thành

- [ ] **TV4.1 / ngày 1–3:** tạo `notebooks/04_train_cnn.ipynb`, ghi GPU/môi trường/seed, dựng train loop trong khi đợi model/loader.
- [ ] **TV4.2 / ngày 4–6:** tạo `scripts/train_spectrogram.py`, `scripts/predict_spectrogram.py` và `configs/spectrogram.json`; cấu hình ghi model, shape, preprocessing, seed, fold, batch size, learning rate, epoch và đường dẫn.
- [ ] **TV4.3 / ngày 6:** chạy forward/loss/backward và thử overfit tập train nhỏ để bắt lỗi; đây là kiểm tra kỹ thuật, không đưa điểm này vào bảng kết quả.
- [ ] **TV4.4 / ngày 7–8:** chạy `cnn_soft_v1`, fit fold 2–4/val fold 1; lưu checkpoint theo KL validation và learning curve. Đo thời gian/VRAM thực tế.
- [ ] **TV4.5 / ngày 9–10:** thử tối đa 1–2 điều chỉnh có lý do; ghi `reports/EXPERIMENT_LOG.csv`: run ID, commit, config, tập ID, seed, epoch tốt nhất, KL/F1, thời gian/GPU và ghi chú. Thí nghiệm nhãn cứng/mềm là mở rộng.
- [ ] **TV4.6 / ngày 11:** giao validation predictions, config/epoch đã khóa và checkpoint qua output Kaggle. **TV5 kiểm tra cùng ID với baseline.**
- [ ] **TV4.7 / ngày 12:** fit lại fold 1–4 bằng epoch đã chốt; xuất `runs/cnn/<run_id>/predictions_test.csv` cho fold 0. Giao đủ config/metric/log cho TV5.
- [ ] **TV4.8 / ngày 13–14:** viết phần Thiết lập thực nghiệm, thời gian/tài nguyên và hướng dẫn chạy; nhờ TV3 load checkpoint/infer lại. Nếu thiếu GPU, giảm batch/model hoặc dùng tập con đã khóa và báo rõ phạm vi dữ liệu.

### TV5 – Các mốc phải hoàn thành

- [ ] **TV5.1 / ngày 1–3:** khóa [RESULTS_TEMPLATE.md](../reports/RESULTS_TEMPLATE.md), metric, fold và tập đánh giá với TV1/TV4; đọc [METHODOLOGY.md](METHODOLOGY.md).
- [ ] **TV5.2 / ngày 3–6:** tạo `notebooks/05_evaluation_report.ipynb` và `scripts/evaluate_predictions.py`; nhận metadata/fold/predictions, ghép theo `label_id`, kiểm tra thiếu/trùng ID và xác suất, gọi helper `src/hms_eeg/evaluation.py`.
- [ ] **TV5.3 / ngày 6–10:** so baseline/CNN/prior cùng validation; F1/confusion matrix dùng `expert_consensus`, KL dùng phiếu chuẩn hóa; báo số bệnh nhân/EEG/đoạn. Không so trực tiếp hai tập ID khác nhau.
- [ ] **TV5.4 / ngày 9–12:** tạo confusion matrix số đếm và chuẩn hóa theo hàng, bảng từng lớp, learning curve và KL theo mức đồng thuận `max(q)`; chốt khoảng đồng thuận trước khi xem test và ghi số mẫu từng khoảng.
- [ ] **TV5.5 / ngày 12:** nhận test của TV1/TV4 và chốt bảng cuối; prior lấy từ dữ liệu fit tương ứng. Chọn 2–3 lỗi để thảo luận, nhờ TV1/TV2 rà; không dùng lỗi test để chọn lại mô hình.
- [ ] **TV5.6 / ngày 13:** ghép phần viết của cả nhóm theo [REPORT_OUTLINE.md](REPORT_OUTLINE.md); tạo `reports/report.docx` hoặc PDF, `reports/slides.pptx` hoặc link slide trong `reports/README.md`.
- [ ] **TV5.7 / ngày 14–15:** đối chiếu hình/bảng với CSV, điền nguồn và đóng góp; TV1 rà số liệu, TV2 rà diễn giải, TV4 rà khả năng chạy lại. Chia slide cho từng người và tập thuyết trình.

## Cách nhận bàn giao

| Hạn | Bên giao → nhận | Đầu ra bắt buộc |
|---|---|---|
| Ngày 3 | TV1 → TV3/TV4/TV5 | Fold + audit + link output Kaggle có phiên bản |
| Ngày 4 | TV2/TV3 → TV4 | Model, shape, protocol và API loader đã thống nhất |
| Ngày 6 | TV1 → TV5; TV3 → TV4 | Baseline validation; loader/batch thật chạy được |
| Ngày 11 | TV4 → TV5 | CNN validation + config/epoch đã khóa |
| Ngày 12 | TV1/TV4 → TV5 | Baseline/CNN trên cùng test fold 0 |
| Ngày 15 | Cả nhóm | Repo + báo cáo + slide + hướng dẫn chạy lại |

`data/processed/` và `runs/` bị Git bỏ qua: giao qua output Kaggle hoặc nơi lưu dùng chung, ghi link/version trong tài liệu của phần đó. Mã và cấu hình nhỏ đưa vào Git. Không đánh dấu task hoàn thành chỉ dựa trên lời báo đã chạy.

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
- Khi dùng notebook tham khảo: ghi nguồn/version, kiểm tra framework/dataset phụ thuộc, thay split bằng fold của nhóm và bỏ phần submit nếu không dùng. Tên/điểm LB của nguồn không phải cam kết kết quả BTL.
- Mỗi thành viên giao phần viết báo cáo của mình cho TV5; ưu tiên baseline/CNN chạy được và kết quả tái lập trước ensemble hoặc mô hình thứ ba.
