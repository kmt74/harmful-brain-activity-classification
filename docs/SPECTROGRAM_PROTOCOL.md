# Quy trình spectrogram và nhãn (TV3)

**Hạn giao diện:** 27/11/2026. **Hạn dataloader chạy được:** 29/11/2026.

Theo checklist TV3 trong [TEAM_PLAN.md](TEAM_PLAN.md). Nguồn và thứ tự đọc ở [lộ trình TV3](REFERENCES.md#tv3). Ưu tiên spectrogram Kaggle cung cấp; tự tạo spectrogram từ EEG là phần mở rộng.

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

Mỗi phần tử là dictionary gồm `inputs` (tensor đầu vào), `target_probs` (sáu xác suất từ `VOTE_COLUMNS` chia tổng phiếu), `consensus` (chỉ số nhãn cứng) và `label_id`. Dùng fold 2–4 để fit, fold 1 để chọn mô hình, fold 0 để đánh giá cuối. Kiểm tra không trùng bệnh nhân giữa các tập. Khi fit cuối trên fold 1–4, tính lại các thống kê chuẩn hóa trên phần fit đó.

## Smoke test bắt buộc

- In shape và dtype của một batch, xác nhận khớp `docs/MODEL_SELECTION.md`.
- Kiểm tra tensor hữu hạn, mục tiêu không âm và tổng xác suất mỗi hàng bằng 1.
- Kiểm tra `label_id` duy nhất trong một tập; ghi rõ cách xử lý file/offset không hợp lệ.
- Chạy một batch qua `forward` của TV2 trước khi bàn giao cho TV4.

## Xác nhận bàn giao ngày 6

- Nguồn tham khảo + version, phần preprocessing đã dùng/chỉnh: Chưa ghi.
- Link/version output `train_folds.csv` nhận từ TV1: Chưa nhận.
- Link/version notebook `03_spectrogram_dataset.ipynb`: Chưa có.
- Commit loader, shape/dtype và batch forward/backward: Chưa chạy.
- Danh sách/quy tắc mẫu bị loại và số mẫu còn lại theo tập: Chưa kiểm tra.
- TV4 kiểm tra và ngày xác nhận: Chưa xác nhận.
