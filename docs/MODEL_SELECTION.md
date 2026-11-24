# Nghiên cứu và chọn mô hình (TV2)

**Hạn chốt:** 27/11/2026. Điền sau khi xem dữ liệu spectrogram thật và thống nhất với TV3/TV4.

| Phương án | Đầu vào và shape | Kiến trúc/số tham số | Loss/đầu ra | Chi phí train dự kiến | Ưu điểm, rủi ro | Nguồn |
|---|---|---|---|---|---|---|
| 1D CNN trên EEG thô (tham chiếu) | | | | | | |
| 2D CNN nhỏ trên spectrogram | | | | | | |
| 2D CNN phương án khác | | | | | | |

## Quyết định

- **Kiến trúc 2D CNN chính:** Chưa chốt.
- **Vì sao chọn:** Chưa chốt.
- **Shape đầu vào thống nhất với TV3:** Chưa chốt.
- **Thông số chạy đầu tiên:** batch size ___, learning rate ___, số epoch tối đa ___, seed 42.
- **Tiêu chí chọn checkpoint:** KL thấp nhất trên fold 1 validation.
- **Điều kiện dừng nếu thiếu tài nguyên:** Chưa chốt.

## Hợp đồng mã với TV4

`src/hms_eeg/spectrogram_model.py` phải nhận tensor `(batch, channel, frequency, time)` và trả tensor logits `(batch, 6)` theo thứ tự `VOTE_COLUMNS`. Ghi số tham số và kết quả forward trên một batch giả. Không dùng fold 0 để chọn kiến trúc hoặc thông số.
