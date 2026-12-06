> **Kế hoạch dữ liệu hiện hành là [v7 full-data/submission](COMPETITION_V7.md).** Những mô tả giữ test nội bộ v6/v5 trong tài liệu này là lịch sử. Công thức hybrid vẫn được hỗ trợ trong v7 như lựa chọn thử nghiệm.

# Hybrid loss thử nghiệm cho năm backbone HMS

Phát hành theo yêu cầu nhóm ngày 05/12/2026. Đây là cấu hình đề xuất để chạy kiểm chứng, **chưa có kết quả huấn luyện HMS chứng minh tốt hơn KL thuần**, không bảo đảm giảm overfitting. Không gọi đây là phương pháp đã được tái lập từ báo cáo loss gốc: báo cáo gốc đề xuất KL là chính; hybrid là thí nghiệm bổ sung mới.

## Công thức đã triển khai

Với `q` là tỷ lệ sáu cột phiếu, `p=softmax(logits)`, `y` là expert_consensus, `v` là tổng số phiếu:

```text
g_i = 1 nếu v_i >= 10 và q_i[y_i] >= 0,8; ngược lại g_i = 0
KL_i = sum_c q_ic * (log(q_ic) - log(p_ic))
CE_i = -log(p_i[y_i])
Focal_i = -(1 - p_i[y_i])^2 * log(p_i[y_i])

L_train = mean(KL_i) + 0,10 * mean(g_i * CE_i) + 0,05 * mean(g_i * Focal_i)
```

Tất cả mean chia cho **toàn bộ số mẫu batch**, không chia riêng số mẫu qua gate. Không có mẫu đạt điều kiện thì hai hạng phụ bằng 0 và loss trở về KL; không chia cho 0 hoặc làm một mẫu hiếm có trọng số phụ quá lớn. `p_i[y_i]` trong Focal không bị detach, nên có đủ đạo hàm của hệ số focal.

- **KL, trọng số 1:** học từ toàn bộ phân bố phiếu của mọi mẫu; không loại các mẫu ít phiếu/bất đồng.
- **Hard CE, trọng số 0,10:** nhấn thêm lớp consensus khi có nhiều phiếu và đồng thuận cao. Đây là giả định thiết kế nhằm hạn chế ép nhãn cứng lên mẫu bất đồng, không phải chứng minh các mẫu qua gate đều có nhãn đúng.
- **Focal, trọng số 0,05, gamma=2:** giảm tương đối đóng góp của mẫu đã dự đoán đúng dễ, tập trung hơn vào mẫu model đang khó trong nhóm qua gate. Không tự cân số bệnh nhân/lớp và không thay việc chia dữ liệu.
- **Soft CE:** vẫn tính và ghi log, không cộng thêm. Với cùng q/reduction/trọng số, SoftCE = KL + H(q); cộng alpha KL + beta SoftCE chỉ nhân gradient KL với alpha+beta, không thêm hướng học mới. Các hiệu ứng do thay scale/optimizer vẫn có thể khác khi cộng mà không chuẩn hóa.

Hard CE và Focal là mục tiêu khác KL; chúng có thể kéo dự đoán xa tỷ lệ phiếu thật, làm KL validation **xấu đi** dù accuracy tăng. Các hệ số/gate là điểm bắt đầu do nhóm chọn, không suy ra từ kết quả HMS đã chạy. Không tăng hệ số chỉ vì train loss còn cao.

## Metric, log và early stopping

Validation luôn tính **KL thuần, không trọng số trên mọi mẫu validation**, cùng macro-F1/accuracy, từng lớp và confusion matrix. Chọn `best.pt` và early stopping patience 4 bằng `val_kl`, tối đa 15 epoch. Không early stop bằng tổng hybrid loss hoặc bỏ mẫu không qua gate khỏi validation.

Log tách rõ:

| Trường history | Ý nghĩa |
|---|---|
| `train_objective` | Tổng KL + 0,10 CE gated + 0,05 Focal gated trong lúc cập nhật |
| `train_kl` | KL thuần trên cùng batch, ghi riêng để theo dõi |
| `train_soft_ce` | Soft CE đối chiếu, không cộng vào tổng |
| `train_hard_ce_gated` | Mean CE sau gate, trước hệ số 0,10 |
| `train_focal_gated` | Mean Focal sau gate, trước hệ số 0,05 |
| `train_gate_fraction` | Tỷ lệ mẫu batch đủ phiếu và đồng thuận |
| `val_kl` | Metric KL thuần cuối epoch, dùng chọn checkpoint |

`events.jsonl` ghi từng batch, objective/KL và thành phần; config/manifest pin công thức, hệ số, gamma, gate, reduction. Không so trực tiếp tổng hybrid train loss với KL validation để kết luận overfit. Ngay cả train KL online và validation KL cuối epoch cũng không đo tại cùng checkpoint.

## So sánh có cơ sở và dùng chung cho nhóm

Cả năm model dùng cùng loss config và split trong bảng chính, chỉ thay backbone. Tiến có thể chạy thêm **một lượt KL thuần trên cùng mapping v6** làm ablation bằng [notebook KL v6 đã lưu](../notebooks/archive/01_tien_small_cnn_v6_kl.ipynb). Giữ cùng model, seed, input, optimizer, budget và early-stopping rule. Chọn cấu hình bằng validation; kết quả v5 không chứng minh gain của hybrid vì khác split. Chỉ đánh giá test khi cả bảng đã khóa và không tuning lại theo test.

Bản hybrid dùng protocol `hms-shared-v6-hybrid-90-5-5`, output `tien_small_cnn_v6_hybrid`, bundle `artifacts/hms_shared_split_v6_hybrid`. Mapping không đổi so với v6 KL, SHA256 `80e50c2a8ca2503cab1f42cd19aa2246b690dd8d7334dc4af85bbaaccc7be39b`; protocol/loss hash khác. **Không resume checkpoint KL vào run hybrid.** Nếu thí nghiệm không cải thiện KL validation, giữ KL thuần là kết quả hợp lệ, không phải thất bại bắt buộc sửa split.

## Nguồn và kiểm chứng

[PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) mô tả cả target dạng chỉ số và phân bố xác suất. [Bài Focal Loss gốc](https://arxiv.org/abs/1708.02002) đề xuất cơ chế giảm trọng số mẫu dễ trong phát hiện vật thể; đó không phải bằng chứng hybrid này tốt trên EEG HMS.

Code: `src/hms_eeg/losses.py`, gọi trực tiếp từ train loop chung; Dataset cung cấp tổng phiếu thật. Unit tests dùng logits cố định để kiểm tra công thức/gradient, gate, gamma=0, logits cực trị, hệ số phụ bằng 0, dữ liệu lỗi và phiên bản protocol. Kiểm tra notebook trên dữ liệu thật chặn model/optimizer, tính các thành phần từ logits cố định và nhãn thật trong `loss_preflight.json`. Các kiểm tra này xác minh phần mềm, không đo hiệu quả học hay độ chính xác model.
