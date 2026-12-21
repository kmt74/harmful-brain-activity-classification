# Khung báo cáo và slide HMS của nhóm

## Tên đề tài gợi ý

**So sánh các biểu diễn EEG và mô hình học sâu trong dự đoán phân bố hoạt động não bất thường trên dữ liệu HMS**.

Đóng góp vừa sức: một protocol tái lập theo bệnh nhân, đối chứng nhiều backbone; ba biểu diễn/kiến trúc bổ sung; kiểm tra ensemble và độ ổn định trên patient CV. Không tự nhận phương pháp mới/SOTA lâm sàng nếu chỉ triển khai adaptation.

## 1. Vấn đề và mục tiêu

Giải thích SZ, LPD, GPD, LRDA, GRDA, Other là mẫu hoạt động EEG, không phải sáu chẩn đoán bệnh. Chuyên gia bất đồng nên đầu ra cần phân bố xác suất. Mục tiêu dự đoán giống phân bố phiếu, khả năng khái quát sang bệnh nhân khác, chi phí phù hợp Kaggle.

Hình: một cửa sổ waveform+spectrogram và sáu vote; sơ đồ đầu vào→q/p→KL. Các tuyên bố y học cần dẫn nguồn chuyên môn, không suy ra an toàn lâm sàng từ score Kaggle.

## 2. Nghiên cứu liên quan

Chia ba nhóm: spectrogram-CNN; raw EEG/sequence; learned representation/fusion. Dẫn Sony/CWT, hạng3 CNN–Squeezeformer, VIPEEGNet và mô tả khác biệt của bản nhóm. Foundation model/Mamba là hướng mở rộng đã khảo sát, không ghi như phương pháp nhóm đã thực nghiệm.

Bảng: nguồn/năm, input, kiến trúc, dữ liệu đánh giá, metric, code và khả năng so sánh. Các điểm paper là kết quả tác giả, đặt bảng riêng. Nguồn và đánh giá SOTA: [SOURCES.md](../hms_research_survey_20261221/SOURCES.md).

## 3. Dữ liệu và EDA

Nêu 106.800 dòng/1.950 bệnh nhân, nhiều đoạn cùng recording; cùng bệnh nhân không được ở hai tập. Phân biệt 50 giây ngữ cảnh EEG, 10 giây được gán nhãn và 600 giây spectrogram. Trình bày offset bằng ví dụ cụ thể.

Tối thiểu cần hình/bảng: phân bố nhãn cứng/mềm, số bệnh nhân mỗi lớp, số phiếu, agreement/entropy, số cửa sổ mỗi bệnh nhân/EEG, chồng lấn và chất lượng tín hiệu thiếu/flatline. Preflight 12 mẫu chỉ là kiểm kỹ thuật. Notebook 13 xuất EDA và hỗ trợ scan chất lượng raw; chỉ kết luận toàn dataset khi đã scan đầy đủ.

Nêu rõ không có nhãn hidden test; đủ nhãn train cho internal validation/CV. Không tìm/mở hoặc suy diễn nhãn test ẩn.

## 4. Phương pháp

Sơ đồ chung:

```mermaid
flowchart TD
  A[Metadata và mapping bệnh nhân khóa] --> B[Soft votes sáu lớp]
  A --> K[Kaggle spectrogram full + center]
  A --> R[Raw50s đúng offset / bipolar / lọc / scale]
  R --> W[Waveform + CNN-Squeezeformer]
  R --> C[CWT + B3]
  R --> I[Learned EEG-to-image + B3]
  K --> S[Backbone baseline / B3-KL control]
  B --> L[KL thuần]
  W --> P[Sáu logits / xác suất]
  C --> P
  I --> P
  S --> P
  P --> L
  P --> E[Equal probability ensemble]
```

Giải thích riêng từng block và hình đầu vào, công thức q, KL(q||p); Soft CE = KL + H(q) nên cùng gradient. Không dành nhiều trang kể tên loss không dùng. Nêu AdamW/cosine/AMP/patience; những khác biệt về recipe, batch, LR, pretraining, input và lý do.

Đối với EEG-to-image/CNN–Squeezeformer của nhóm, dùng tên "inspired/compact adaptation", vẽ kiến trúc thực tế của code. Không chép số tham số/độ chính xác của paper vào model nhóm. Source code và runtime hash phải đi cùng kết quả.

## 5. Thiết kế thí nghiệm

Ba câu hỏi: biểu diễn có giúp không, mô hình chuỗi có bổ sung không, ensemble có đáng chi phí không? Phân biệt so sánh backbone có kiểm soát ở đợt 1 và so sánh hệ thống ở đợt 2.

Development 90/10 để sàng lọc; 5 outer folds theo bệnh nhân, mỗi outer-train có inner validation cho early stopping; outer chỉ đánh giá. Phải khai báo việc chọn shortlist từ development trên cùng cohort; không tự nhận cohort bên ngoài. Full fit 106.800 dòng chỉ để submission.

Bảng thiết lập:

| Run ID | Input/context | Model | Pretrain | Loss | LR/batch/seed | Split hash | Best epoch | GPU |
|---|---|---|---|---|---|---|---|---|
| Điền từ config | | | | | | | | |

## 6. Kết quả

### A. Baseline đợt1 — giữ loss thực tế đã chạy

| Backbone | Loss thực tế | Dev KL ↓ | Macro-F1 ↑ | Params | Time/VRAM |
|---|---|---|---|---|---|
| Small CNN | Chép config | Chưa nhập | | | |
| ResNet18 | Chép config | Chưa nhập | | | |
| EfficientNet-B0 | Chép config | Chưa nhập | | | |
| EfficientNetV2-B3 | Chép config | Chưa nhập | | | |
| ConvNeXt-Tiny | Chép config | Chưa nhập | | | |

### B. Hệ thống đợt2 — KL thuần, development sàng lọc

| Cấu hình | Dev KL ↓ | Macro-F1 ↑ | Soft Brier ↓ | Best epoch | Time/VRAM |
|---|---|---|---|---|---|
| B3-KL input cũ | Chưa chạy/nhập | | | | |
| EEG-to-image+B3 | Chưa chạy | | | | |
| CWT+B3 | Chưa chạy | | | | |
| CNN–Squeezeformer | Chưa chạy | | | | |
| Equal ensemble (khóa members) | Chưa chạy | | | Không train | |

### C. Xác nhận OOF cho hai recipe chốt

| Hệ thống | Fold0 KL | Fold1 | Fold2 | Fold3 | Fold4 | Pooled OOF KL | Patient-mean KL | CI95 |
|---|---|---|---|---|---|---|---|---|
| A | Chưa chạy | | | | | | | |
| B | Chưa chạy | | | | | | | |
| Equal A+B | Chưa chạy | | | | | | | |

Không thay pooled OOF bằng trung bình fold không trọng số nếu kích thước fold khác; báo cả hai nếu cần. Score các fold có thể tương quan do cùng cohort và tập train chồng nhau. Bootstrap theo bệnh nhân thể hiện uncertainty của mẫu đánh giá, không thay cho đo biến thiên giữa các seed train.

### D. Ablation tối thiểu

| So sánh | Cần giữ cố định | Có thể kết luận |
|---|---|---|
| B3-hybrid cũ vs B3-KL | Cùng input/split/init/seed/budget/augment | Tác động objective trên B3 trong recipe này |
| A, B, equal A+B | Cùng ID đánh giá, trọng số cố định | Độ bổ sung của dự đoán và chi phí |
| Input cũ vs CWT vs learned image/raw | Khai báo mọi thay đổi input/pretrain/LR | So sánh hệ thống; chưa tách tác động của từng module |

Nếu muốn một tuyên bố cụ thể về pretraining/CWT/context, cần thêm ablation đúng mục tiêu, không bắt buộc chạy hết. Kết quả âm cũng phải giữ, không chỉ chọn bảng tăng điểm.

### E. Kaggle riêng

| Model/submission version | Full-fit rows | Epoch | Checkpoint hash | Score Kaggle thực trả | Loại score/ngày |
|---|---|---|---|---|---|
| Chưa nộp | | | | Không bịa | |

Không ghi accuracy/F1 hidden test khi chỉ có KL từ Kaggle. Full-fit không được chấm lại validation cũ rồi báo là kết quả ngoài mẫu.

## 7. Phân tích và thảo luận

Phân tích lớp nhầm nhau, nhãn ít phiếu/đồng thuận thấp, lỗi mỗi bệnh nhân, learning curve/overfit, khác biệt giữa các đầu vào, kênh thiếu và chi phí CWT/ImageNet. Chọn vài ca đúng/sai với waveform, spectrogram, q và p. Grad-CAM/occlusion nếu làm là mô tả định tính, không chứng minh mô hình phát hiện đúng cơ chế sinh lý.

Tránh khẳng định phân phối "hoàn toàn giống nhau" hoặc thiết kế split bảo đảm không overfit. Tách bệnh nhân, stratification và audit giúp giảm rủi ro và đo độ lệch; không bảo đảm khả năng khái quát hóa.

## 8. Hạn chế và tương lai

Hạn chế: một cohort, development dùng nhiều lần, nhãn chủ quan, cửa sổ chồng lấn, các dòng cùng bệnh nhân không độc lập, pretraining khác nhau và chưa kiểm chứng trên quần thể lâm sàng khác. Lọc raw không có tính nhân quả; chưa xác nhận lâm sàng bên ngoài. Hướng tiếp: ngữ cảnh 10 so với 50 giây, STFT so với CWT với cùng backbone, EEG foundation model, curriculum theo chất lượng hoặc fusion học được; mỗi hướng cần thí nghiệm có kiểm soát.

## 9. Kết luận và tái lập

Trả lời ba câu hỏi bằng số liệu nhóm, nêu phương án chốt và đánh đổi chi phí. Phụ lục: commit/runtime, split/protocol SHA, config, tài nguyên, URL Kaggle, artifact manifest, seed, weights, log và giới hạn tái lập. Chỉ tuyên bố đã train những run thực sự hoàn thành.

## Dàn ý thuyết trình 20–22 slide

1. Đề tài/thành viên; 2. Vấn đề; 3. Sáu mẫu EEG; 4. Mục tiêu/câu hỏi; 5. Dữ liệu/votes; 6. 50s/10s/600s và offset; 7. EDA/quality; 8. Split bệnh nhân và leakage; 9. Pipeline chung; 10. Tiền xử lý raw/spec; 11. KL với nhãn mềm; 12. Năm baseline; 13. EEG-to-image; 14. CWT; 15. CNN–Squeezeformer; 16. Thiết lập/công bằng; 17. Kết quả development; 18. Outer/inner CV và OOF; 19. Ablation/ensemble; 20. Lỗi/chi phí; 21. Kaggle/hạn chế; 22. Kết luận/tái lập.

Học cấu trúc vấn đề → dữ liệu → các block phương pháp → ablation → kết quả của PDF tham khảo. Không chuyển Dice/Tversky hay nnU-Net segmentation sang EEG classification khi không có mục tiêu và nhãn tương ứng.
