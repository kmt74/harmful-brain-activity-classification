> **Kế hoạch dữ liệu hiện hành là [v7 full-data/submission](COMPETITION_V7.md).** Những mô tả giữ test nội bộ v6/v5 trong tài liệu này là lịch sử. Công thức hybrid vẫn được hỗ trợ trong v7 như lựa chọn thử nghiệm.

> Bản hiện hành: [v6 90/5/5 và early stopping chung](PROTOCOL_V6.md). Các số chia tập v3/v5 bên dưới là lịch sử rà soát, không phải mapping hiện hành.

# Giao thức chung và đối chiếu các báo cáo HMS

Ngày rà soát 30/11/2026. Yêu cầu hiện tại là năm thành viên chạy năm backbone trên cùng dữ liệu, preprocessing và loss. Notebook chính là [00_shared_hms_pipeline.ipynb](../notebooks/00_shared_hms_pipeline.ipynb), tự chứa mã để chạy trên Kaggle hoặc máy cá nhân.

## Kết quả rà soát nguồn

Đã đọc toàn bộ nội dung văn bản, bảng và mã của bốn tệp do nhóm cung cấp; các đề xuất trong tài liệu là nguồn tham khảo, không thay cho yêu cầu hiện tại.

| Tệp | Kết luận dùng cho thí nghiệm | Việc chưa được chứng minh |
|---|---|---|
| `Bao_cao_Loss_HMS.docx` | KL trên tỷ lệ phiếu là loss chung phù hợp; Soft CE có cùng gradient trong cùng điều kiện | Không có kết quả huấn luyện thật của nhóm trong tài liệu này |
| `Báocao.docx` | Giữ pipeline TV3: crop theo offset, reindex timestamp, 4 vùng, mask/log/quantile/Z-score | Báo cáo nêu kiểm tra một số mẫu, chưa có KL validation của ablation preprocessing hoặc audit toàn tập |
| `Khao_sat_mo_hinh_HMS_EEG_2026.docx` | Tách single model/ensemble; kiểm tra nguồn pretrained; phân biệt điểm trên các test khác nhau | Chưa tải/chạy xác nhận weights và chưa benchmark các phương pháp trên split của nhóm |
| `03_spectrogram_dataset.ipynb` | Có triển khai loader/preprocessing/loss, có thể dùng làm nền | Bản được gửi có 46 cell, không có output lưu; không thể lấy chuỗi PASS trong code làm bằng chứng đã chạy |

Các điểm leaderboard và nghiên cứu 2025–2026 trong báo cáo khảo sát không được dùng làm kết quả BTL hay xếp hạng mô hình nội bộ. Đợt này chỉ đối chiếu API/giao thức với nguồn chính thức, không tuyên bố đã kiểm chứng độc lập mọi DOI và kết quả trong tài liệu khảo sát.

## Năm giải pháp nên chạy trước

| Người | Model | Lý do và giới hạn |
|---|---|---|
| Tiến | Small CNN tự viết, 3 khối Conv + pooling, global pooling + head 6 logits | Mốc đơn giản cùng đầu vào; phụ trách thêm prior baseline và phát hành split |
| Nhương | ResNet-18 (`resnet18`) | Mốc CNN residual dễ kiểm tra |
| Thảo | EfficientNet-B0 (`efficientnet_b0`) | Backbone gọn thuộc hướng CNN phổ trong tài liệu nhóm |
| Mạnh | EfficientNetV2-B3 (`tf_efficientnetv2_b3`) | Đối chiếu họ kiến trúc của VIPEEGNet; không gọi model phổ Kaggle này là tái lập VIPEEGNet |
| Kiên | ConvNeXt-Tiny (`convnext_tiny`) | Họ CNN hiện đại có trong khảo sát; tổng hợp metric trên cùng ID |

Khởi tạo ngẫu nhiên cho cả năm trong bảng chính. Cùng tensor `(B,4,100,300)`, không resize, không tăng cường dữ liệu, KL batchmean không trọng số, seed 42, AdamW/lr 3e-4/weight decay 1e-2, batch 16, tối đa 15 epoch, patience 4 theo KL validation. Đây là so sánh kiến trúc dưới cùng ngân sách; cấu hình cố định không bảo đảm từng kiến trúc đã được tối ưu riêng.

Nếu muốn thí nghiệm pretrained, phát hành một cấu hình riêng cho toàn bộ các model có thể đối chiếu và nêu rõ khác biệt của small CNN. Không trộn với bảng kiến trúc từ đầu. Mỗi người có cùng số lượt tuning; chỉ dùng validation. Nếu đủ GPU, lặp cả năm ở seed 43 và 44, báo toàn bộ seed.

CBraMod, MORGOTH và các mô hình 1D/fusion cần EEG thô, montage/patch/adapter và kiểm tra nguồn tiền huấn luyện riêng; vì vậy để thành nghiên cứu mở rộng sau bảng chính. Không thể vừa yêu cầu preprocessing giống hệt nhau vừa tuyên bố đã tái lập nguyên hệ thống đa đầu vào của các bài báo đó.

## Cách chia dữ liệu khách quan

Đã chia dữ liệu thật ngày 30/11/2026 theo giao thức v3: train 85.405 mẫu/1.561 bệnh nhân, validation 10.677/194, test 10.718/195 (10,036%). Toàn bộ 106.800 mẫu được dùng, không trùng patient/EEG/spectrogram ID giữa fold. Khởi tạo 10 fold bằng StratifiedGroupKFold không shuffle, sau đó cân số dòng, consensus counts, soft-target mass và số bệnh nhân bằng các bước di chuyển/đổi chỗ nguyên bệnh nhân, seed 42. Đây là stratification dựa trên metadata trước khi train, không dùng điểm test. Mục tiêu 80/10/10, tỷ lệ thực tế lệch nhẹ vì bệnh nhân không chia nhỏ được.

Notebook kiểm tra patient/EEG/spectrogram ID không vượt fold, mọi lớp có trong ba phần, phân bố consensus, phân bố phiếu trung bình theo đoạn, tổng khối lượng phiếu, số bệnh nhân mỗi lớp, số phiếu/độ đồng thuận và số đoạn mỗi bệnh nhân. Chênh lệch phân phối trên 5 điểm phần trăm được cảnh báo để mô tả, không tự tìm seed theo điểm test.

Split chính thức ở `artifacts/hms_shared_split_v3/`, được nhúng vào notebook cùng checksum. Các thành viên giữ `CREATE_SPLIT=False`, chỉ gắn dữ liệu competition; notebook khôi phục đúng mapping và kiểm tra metadata/protocol/hash. SHA-256 mapping: `e07d3d907e5780b82e65096f855a94a9573b9aa2d6e9a6e56bce8a37ddf10fd5`. Không dùng manifest v1/v2 cũ, không tái tạo mỗi máy. Xem [hướng dẫn join/add data và chia tập](KAGGLE_SETUP.md).

Nhãn test có sẵn trong `train.csv` nên khóa test là quy ước thực nghiệm, không phải quyền truy cập bảo mật. Chỉ xem phân phối metadata phục vụ kiểm kê, không xem điểm model/test signal để thiết kế kiến trúc. Sau khi khóa cả năm phương pháp bằng validation, khởi tạo mới và fit folds 1–9 (90%) với số epoch đã chọn; đánh giá fold 0 một đợt cho cả bảng, không tuning lại theo test.

## Đánh giá bắt buộc ở cuối mỗi notebook

Mỗi thành viên giữ cell cuối có tag `final-evaluation`. Nó xuất KL, accuracy, macro-F1, balanced accuracy, số mẫu/bệnh nhân, cấu hình model/seed/hash, precision/recall/F1/support từng lớp, confusion matrix đếm và chuẩn hóa, learning curve. Kết quả development/validation và final/test được tách rõ. Không tự mở test lần nữa khi tổng hợp: đọc lại dự đoán đã xuất từ đợt test được mở khóa.

Đầu ra chung là `results_summary.csv` và mỗi run có `evaluation/summary.csv`, `per_class.csv`, `confusion_matrix.csv`, `confusion_matrix_normalized.csv`, `confusion_matrix.png`, `learning_curve.png`, `metrics.json`. Predictions theo `label_id` và config vẫn đi kèm run. Nối summary của năm người chỉ khi cùng split hash, metadata hash và protocol version. Chưa train thì lưu `evaluation_status.json` với `status=not_run`, không điền điểm giả.

Không oversample trước chia tập. Không tự lọc mẫu ít phiếu hay lỗi riêng từng model. Kiểm tra theo ID không phát hiện bản sao tín hiệu đã đổi tên; khi ghép nhiều nguồn cần xác minh nội dung và bệnh nhân gốc. Pretrained từ EEG lâm sàng cần kiểm tra trùng nguồn/bệnh nhân riêng.

## Phần cần hoàn thiện

1. **Chạy các backbone.** Dữ liệu thật đã được giải nén, kiểm kê và chia; chưa train năm model hoặc đánh giá model trên test. Dữ liệu thô giữ ở ổ D, không commit lên Git.
2. **Audit và chất lượng.** Full audit chung được lưu cùng bundle; notebook kiểm tra hash và chạy lại smoke test train. Có thể bật `RUN_FULL_SIGNAL_AUDIT=True` nếu cần đo lại toàn bộ. Không tự loại mẫu ít phiếu/kênh lỗi riêng từng model; phải ghi rõ ảnh hưởng chất lượng và phiên bản hóa nếu thay phạm vi dữ liệu.
3. **Đóng băng preprocessing.** 0.995 và Z-score theo cửa sổ là baseline có cơ sở triển khai, chưa phải tối ưu. Nếu thử biến thể, làm trước bảng model trên validation và chạy lại đồng bộ cả năm.
4. **Viết năm backbone.** Notebook cố ý chỉ cung cấp tên/giao diện theo yêu cầu; `build_model()` là vị trí thành viên phải triển khai. Train loop/model selection/final fit có sẵn. Kiểm tra forward/backward, overfit ít mẫu train, đo tài nguyên trước train đầy đủ.
5. **Kết quả và báo cáo.** Mỗi run bàn giao config/version/seed/split hash, history, checkpoint, predictions theo `label_id`, KL chính, macro-F1 và confusion matrix; thêm thời gian/GPU/số tham số. Đánh giá cùng ID và không lấy metric tổng hợp làm số liệu HMS.
6. **Phân tích thần kinh.** Bổ sung ví dụ train có nhãn/offset, ca nhầm lớp, mức đồng thuận, mối liên hệ phổ với các mẫu SZ/LPD/GPD/LRDA/GRDA. Other không đồng nghĩa hoàn toàn bình thường; không khẳng định chẩn đoán bệnh.
7. **Độ bất định và tái lập.** Nếu đủ nguồn lực, ba seed và bootstrap theo bệnh nhân trên chênh lệch KL của các model cùng test. Chạy lại từ notebook/manifest trong môi trường mới.

## Nguồn chính đối chiếu

- [HMS Data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data)
- [StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)
- [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html)
- [timm model families](https://huggingface.co/docs/timm/models)

Ba báo cáo Word gốc giữ nguyên ngoài repo; không phát hành lại tài liệu cá nhân khi merge.
