# Nghiên cứu và chọn mô hình (TV2)

## Quyết định cho bảng năm backbone ngày 30 tháng 11 năm 2026

Nhóm dùng Small CNN, ResNet-18, EfficientNet-B0, EfficientNetV2-B3 và ConvNeXt-Tiny trên cùng phổ Kaggle 4 kênh.
Đây là đề xuất thực nghiệm, chưa phải thứ hạng chất lượng. Xem [bảng phân công và đối chiếu báo cáo](SHARED_PIPELINE_REVIEW.md)
và [notebook chung](../notebooks/00_shared_hms_pipeline.ipynb). Khởi tạo từ đầu trong bảng chính để giữ cùng điều kiện.
VIPEEGNet, CBraMod, MORGOTH và fusion là hướng mở rộng; không gọi backbone EfficientNetV2 trên phổ
có sẵn là tái lập VIPEEGNet. Các mẫu cũ bên dưới dùng để ghi thêm nghiên cứu và lý do chọn.

## Mẫu kế hoạch ban đầu

**Hạn chốt:** 27/11/2026. Điền sau khi xem dữ liệu spectrogram thật và thống nhất với TV3/TV4.

Theo checklist TV2 trong [TEAM_PLAN.md](TEAM_PLAN.md). Đọc theo [lộ trình TV2](REFERENCES.md#tv2); ghi phiên bản nguồn thực dùng bên dưới. Các ô chưa điền là công việc cần thực hiện.

## Nhật ký đọc nguồn

| Nguồn/URL + version hoặc commit | Input và kiến trúc | Nhãn/loss, split/metric | Giới hạn | Ý tưởng hoặc mã nhóm sẽ dùng/chỉnh |
|---|---|---|---|---|
| EfficientNet Starter | Chưa đọc | | | |
| WaveNet Starter (tham chiếu) | Chưa đọc | | | |
| SPaRCNet / nguồn bổ sung | Chưa đọc | | | |

## Bảng lựa chọn

| Phương án | Đầu vào và shape | Kiến trúc/số tham số | Loss/đầu ra | Chi phí train dự kiến | Ưu điểm, rủi ro | Nguồn |
|---|---|---|---|---|---|---|
| 1D CNN trên EEG thô (tham chiếu) | | | | | | |
| 2D CNN nhỏ trên spectrogram | | | | | | |
| EfficientNet-B0 trên spectrogram | | | | | | |

## Quyết định

- **Kiến trúc 2D CNN chính:** Chưa chốt.
- **Vì sao chọn:** Chưa chốt.
- **Shape đầu vào thống nhất với TV3:** Chưa chốt.
- **Thông số chạy đầu tiên:** batch size ___, learning rate ___, số epoch tối đa ___, seed 42.
- **Tiêu chí chọn checkpoint:** KL thấp nhất trên fold 1 validation.
- **Điều kiện dừng nếu thiếu tài nguyên:** Chưa chốt.

## Hợp đồng mã với TV4

`src/hms_eeg/spectrogram_model.py` phải nhận tensor `(batch, channel, frequency, time)` và trả tensor logits `(batch, 6)` theo thứ tự `VOTE_COLUMNS`. Ghi số tham số và kết quả forward trên một batch giả. Không dùng fold 0 để chọn kiến trúc hoặc thông số.

## Xác nhận bàn giao ngày 4

- Link/version notebook `02_model_research.ipynb`: Chưa có.
- Commit mã model và cấu hình gợi ý: Chưa có.
- Shape, số tham số và kết quả forward: Chưa chạy.
- TV4 kiểm tra và ngày xác nhận: Chưa xác nhận.
