> **Kế hoạch dữ liệu hiện hành là [v7 full-data/submission](COMPETITION_V7.md).** Những mô tả giữ test nội bộ v6/v5 trong tài liệu này là lịch sử. Công thức hybrid vẫn được hỗ trợ trong v7 như lựa chọn thử nghiệm.

# Split v6: 90/5/5, kiểm tra validation và early stopping chung

Phát hành 05/12/2026; bản mặc định là **v6-hybrid**, loss thử nghiệm KL + 0,10 Hard CE + 0,05 Focal (gamma=2), hai hạng phụ chỉ khi ≥10 phiếu và q(consensus)≥0,8. Soft CE chỉ để theo dõi; validation/early stopping dùng KL thuần. Xem [công thức, log và giới hạn](HYBRID_LOSS.md). Hiệu quả của hybrid chưa được train kiểm chứng.

 Chia **96.106 train / 5.332 validation / 5.362 test**, tương ứng 1.754 / 98 / 98 bệnh nhân. Dùng toàn bộ 106.800 đoạn; nguyên bệnh nhân, không giao EEG/spectrogram ID hoặc exact-window hash giữa các tập. Mapping đã nhúng trong notebook, không phải chia lại trên mỗi máy.

SHA256 mapping: `80e50c2a8ca2503cab1f42cd19aa2246b690dd8d7334dc4af85bbaaccc7be39b`.

## Quy ước áp dụng cho cả năm thành viên

| Người | Backbone |
|---|---|
| Tiến | Small CNN |
| Nhương | ResNet-18 |
| Thảo | EfficientNet-B0 |
| Mạnh | tf_efficientnetv2_b3 |
| Kiên | ConvNeXt-Tiny |

1. Cùng mapping/checksum v6, preprocessing, hybrid KL/Hard CE/Focal như [thiết kế loss](HYBRID_LOSS.md), batch 16, AdamW lr 3e-4, weight decay 0,01, seed 42, khởi tạo ngẫu nhiên. Chỉ khác backbone trong bảng chính.
2. **Validation sau mỗi epoch**, `model.eval()` và `torch.no_grad()`, không shuffle/augmentation hoặc cập nhật trọng số trên validation. Theo dõi KL chính; accuracy, macro-F1, từng lớp và confusion matrix là thông tin bổ sung.
3. **Early stopping theo val_kl nhỏ nhất, patience=4, tối đa 15 epoch.** Bốn epoch liên tiếp không cải thiện thì dừng; khi cải thiện, reset bộ đếm. Lưu `best.pt` ngay khi KL tốt hơn; không mặc định chọn epoch cuối hoặc F1 cao nhất. KL không hữu hạn phải dừng báo lỗi.
4. Giữ `last.pt` để resume đúng run, `best.pt` để dự đoán, cùng config/history/log/predictions. Sau train, notebook nạp model mới và kiểm lại toàn bộ validation; cell cuối xuất metric, hình, bảng tổng hợp. Không resume checkpoint v3/v4/v5 trên v6.
5. Giữ test khóa trong lúc phát triển. Mọi thay đổi cấu hình chỉ xem validation và phải lưu như thí nghiệm riêng. Sau khi nhóm chốt cả năm cấu hình, có thể final fit mới trên 95% (folds 1–9) theo số epoch đã khóa, rồi đánh giá test một đợt; không chọn epoch bằng test. Đây là bước tùy chọn sau development, không bật mặc định.

## Cân phân phối và giới hạn

63 tiêu chí metadata từng cặp đạt. Bản v6 còn dùng 48 đặc trưng tín hiệu, cả toàn bộ và trong từng lớp, theo đoạn và trung vị bệnh nhân, để lựa chọn membership. Hai điều kiện phụ về số bệnh nhân/lớp và nhóm độ dài bản ghi dùng dung sai ±60% và ±50% tương đối quanh lượng mục tiêu; các ràng buộc chính hard/soft mass, phiếu/đồng thuận theo lớp và trần chi phối được giữ. Ngưỡng do nhóm thiết kế, không phải chuẩn phổ quát.

Từ ứng viên metadata-only, 339 phép đổi nguyên bệnh nhân hợp lệ trong ngân sách 120 giây giảm max |SMD| từ 1,1523 xuống 0.9969, median |SMD| từ 0,1293 xuống 0.0955, số so sánh >0,2 từ 686 xuống 394/2.016. Lượt bổ sung đổi hai bệnh nhân mỗi phía (90 giây) không cải thiện và không thay mapping. Không chạy backbone hoặc dùng model test score để chọn split.

**Vẫn có đặc trưng lệch; chưa đạt mục tiêu |SMD|≤0,2 ở mọi đặc trưng, không bảo đảm P(X,Y) giống hệt hoặc không overfitting.** Đây là benchmark nội bộ cân có chủ đích, không phải test ngoài. Tín hiệu test đã tham gia thiết kế split nên phải ghi rõ khi báo cáo; không lặp lại chọn split theo điểm model. Bệnh nhân quá lớn để đạt trần lớp được giữ ở train, do đó holdout không đại diện mọi độ dài cực lớn.

Test v6 có 69 bệnh nhân từng thuộc train v5 và 14 từng thuộc validation v5. Không chấm checkpoint cũ trên test mới rồi gọi là đánh giá độc lập. Khởi tạo mới là bắt buộc nếu dùng v6, nhưng không xóa lịch sử phát triển trên dữ liệu này. Giữ toàn bộ run v5 như baseline lịch sử, không ghép điểm v5/v6 thành một bảng cùng split.

## Cách nạp và dùng

- [Notebook chung 00](../notebooks/00_shared_hms_pipeline.ipynb): mặc định `RUN_TRAIN=False`, từng người triển khai `build_model()` theo hợp đồng input `(B,4,100,300)`, output 6 logits rồi bật train.
- [Notebook 01 của Tiến](../notebooks/01_tien_small_cnn.ipynb): đã có Small CNN, mặc định `RUN_TRAIN=True`; bật GPU, Add Input HMS và Run All. Output `/kaggle/working/tien_small_cnn_v6_hybrid/`.
- Chỉ kiểm tra dữ liệu: `RUN_TRAIN=False`, `RUN_FINAL=False`, `RELOAD_RUN_DIR=None`. Không tạo/chạy backbone hoặc optimizer. Có 64 cửa sổ train/validation pin hash nguồn, nhãn, shape/mask và KL formula; kiểm 63 tiêu chí metadata.
- Cả hai giữ `CREATE_SPLIT=False`, `RUN_FINAL=False`, `UNLOCK_TEST=False`. Folds 2–9 chỉ chia lưu trữ trong train 90%; không phải luân phiên tám lượt train.

## Bằng chứng tái lập

[Bundle v6](../artifacts/hms_shared_split_v6_hybrid) có mapping/manifest, phân bố từng lớp, số bệnh nhân và trọng số lớp, ràng buộc từng cặp, audit 48 đặc trưng, 64 cửa sổ kiểm tra, nguồn dữ liệu và lịch sử tiếp xúc v5. Audit chất lượng toàn bộ được dùng lại từ cache đã xác minh vì preprocessing không đổi; không gọi đó là đã quét lại toàn bộ file trong mỗi phiên Kaggle.

Script tạo: `check_test5_feasibility.py`, `check_split_90_5_5.py`, `balance_signal_split.py`, `freeze_split_v6.py`. Cả nhóm chỉ **nạp mapping đã khóa**, không chạy các script chọn split riêng. Solver chỉ cần ở máy điều phối, không cần cài HiGHS trên Kaggle để chạy notebook.
