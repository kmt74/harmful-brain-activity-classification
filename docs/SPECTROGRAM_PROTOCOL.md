# Quy trình spectrogram và nhãn (TV3)

**Hạn giao diện:** 27/11/2026. **Hạn dataloader chạy được:** 29/11/2026.

## Kiểm tra dữ liệu thật

| Mục | Quan sát và quyết định |
|---|---|
| Ví dụ `spectrogram_id`, `label_id` và offset | Chưa kiểm tra |
| Cột thời gian/tần số và số kênh | Chưa kiểm tra |
| Cửa sổ cắt quanh nhãn, số bước thời gian | Chưa chốt |
| Shape tensor trả cho mô hình | Chưa chốt với TV2 |
| Cách xử lý NaN, giá trị cực đoan | Chưa chốt |
| Log-transform, scale và tham số lấy từ train | Chưa chốt |

## Hợp đồng dataloader

Mỗi phần tử cần trả `label_id`, tensor đầu vào, nhãn consensus và mục tiêu sáu xác suất từ các cột `VOTE_COLUMNS` đã chia cho tổng phiếu. Dùng fold 2–4 để fit, fold 1 để chọn mô hình, fold 0 để đánh giá cuối. Kiểm tra không trùng bệnh nhân giữa các tập.

## Smoke test bắt buộc

- In shape và dtype của một batch, xác nhận khớp `docs/MODEL_SELECTION.md`.
- Kiểm tra tensor hữu hạn, mục tiêu không âm và tổng xác suất mỗi hàng bằng 1.
- Kiểm tra `label_id` duy nhất trong một tập; ghi rõ cách xử lý file/offset không hợp lệ.
- Chạy một batch qua `forward` của TV2 trước khi bàn giao cho TV4.
