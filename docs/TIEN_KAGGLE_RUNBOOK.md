# Tiến chạy Small CNN trên Kaggle — v6 90/5/5

**Loss mặc định:** hybrid KL + 0,10 Hard CE + 0,05 Focal, hai hạng phụ chỉ với ≥10 phiếu và q(consensus)≥0,8; Soft CE ghi riêng. Chưa có kết quả chứng minh tốt hơn KL. Validation/early stopping vẫn KL thuần; xem [thiết kế loss](HYBRID_LOSS.md).

Đọc [giao thức v6](PROTOCOL_V6.md). Giữ run v5 và dùng notebook archive v5 nếu cần nạp lại run cũ. V6 phải train từ đầu; không resume checkpoint phiên bản cũ.

1. Tải [01_tien_small_cnn.ipynb](../notebooks/01_tien_small_cnn.ipynb), Import Notebook lên Kaggle.
2. Join/accept rules bằng tài khoản của bạn, Add Input competition HMS. Không upload ZIP 19 GB; cần `train.csv` và `train_spectrograms/` ở `/kaggle/input`.
3. Bật GPU; giữ `RUN_TRAIN=True`, `CREATE_SPLIT=False`, `DEMO_MODE=False`, `RUN_FINAL=False`, `UNLOCK_TEST=False`.
4. Save Version / Run All. Notebook kiểm tra dữ liệu trước rồi train; **validation mỗi epoch, early stopping patience 4 theo KL, tối đa 15 epoch**. Dùng `best.pt` có KL validation thấp nhất.
5. Tải `/kaggle/working/tien_small_cnn_v6_hybrid/tien_small_cnn_outputs.zip` sau khi cell cuối hoàn tất. ZIP chứa best/last weights, optimizer/RNG trong last.pt, config, run.log, events.jsonl, history, dự đoán validation, bảng từng lớp, confusion matrix, learning curve, báo cáo và mapping/checksum.

Chỉ kiểm tra trước: đặt `RUN_TRAIN=False`, `RELOAD_RUN_DIR=None`, `RUN_FINAL=False`. Chế độ này không tạo/chạy model hoặc optimizer. Xem `data_preflight.json`, `preflight_*_checks.csv`, `evaluation_status.json` (not_run).

## Resume hoặc đánh giá lại một run v6

Add Input output cũ. Tiếp tục train: `RESTORE_RUN_DIR=Path("/kaggle/input/<output>/.../small_cnn_seed42_v6_hybrid_development")`, giữ `RUN_TRAIN=True`. Chỉ đánh giá lại: `RUN_TRAIN=False`, `RELOAD_RUN_DIR` trỏ tới cùng loại thư mục. Kiểm tra model/seed/protocol/metadata/mapping trước khi nạp; test vẫn khóa. Khi run đã hoàn tất, không train thêm ngoài budget. Muốn thí nghiệm độc lập, đổi RUN_TAG và giữ mọi output.

`last.pt` atomic lưu epoch gần nhất hoàn tất; ngắt giữa epoch thì lặp lại epoch đó. `best.pt` dùng cho dự đoán. `reload_verification.json` đối chiếu toàn bộ validation khi nạp model mới; `artifact_manifest.json`, bundle manifest và ZIP.sha256 phục vụ kiểm tra file. Có thể dùng `reload_weights.py` trong ZIP để nạp tensor đã qua preprocessing; raw Parquet nên dùng notebook để giữ đúng offset/mask/log1p/quantile/z-score.

Test nội bộ chỉ mở sau khi cả năm cấu hình khóa. Final fit 95% là bước tùy chọn sau development, phải khởi tạo mới theo số epoch chốt từ validation, không early stop theo test. Điểm Kaggle là kết quả riêng, giữ đúng phiên bản run khi tổng hợp.

Chưa có model v6 được train trong lần cập nhật này. Việc kiểm tra phát hành chạy dữ liệu thật và chặn khởi tạo model/optimizer. Bản cập nhật không bảo đảm không overfitting hoặc mọi phân phối tín hiệu giống nhau; xem số liệu/giới hạn trong giao thức v6.
