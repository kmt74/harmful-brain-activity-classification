# Gắn HMS và chạy notebook v6 trên Kaggle

**Loss mặc định:** hybrid KL + 0,10 Hard CE + 0,05 Focal, hai hạng phụ chỉ với ≥10 phiếu và q(consensus)≥0,8; Soft CE ghi riêng. Chưa có kết quả chứng minh tốt hơn KL. Validation/early stopping vẫn KL thuần; xem [thiết kế loss](HYBRID_LOSS.md).

1. Đăng nhập Kaggle, mở competition HMS – Harmful Brain Activity Classification. Chấp nhận rules bằng tài khoản của mình nếu chưa có quyền.
2. Import notebook [00](../notebooks/00_shared_hms_pipeline.ipynb) hoặc [01 của Tiến](../notebooks/01_tien_small_cnn.ipynb). Trong Input → Add Input/Add Data, gắn competition HMS. Phải thấy `train.csv` và `train_spectrograms/`. Không cần upload/giải nén ZIP 19 GB vào working.
3. Notebook tự tìm dữ liệu dưới `/kaggle/input`, kể cả khi Kaggle thay cấu trúc thư mục. Nếu tìm thấy nhiều bản, đặt DATA_ROOT rõ ràng. Không ghi API token vào code.
4. Mapping **v6 90/5/5** đã nhúng sẵn, khôi phục ra `/kaggle/working/hms_shared_split_v6_hybrid/`. Giữ `CREATE_SPLIT=False`; không cần gắn dataset split riêng hoặc cài solver. Checksum và metadata/protocol phải khớp.
5. Bật GPU trước khi train. Notebook 00 mặc định chỉ chuẩn bị dữ liệu, cần triển khai backbone và bật RUN_TRAIN. Notebook 01 đã có Small CNN và mặc định bật train. Để chỉ kiểm tra, đặt RUN_TRAIN=False và không đặt RELOAD_RUN_DIR.
6. Save Version → Save & Run All; tải output/ZIP sau cell đánh giá cuối. **Validation mỗi epoch, early stopping patience 4 theo KL validation thấp nhất, tối đa 15 epoch.** Test vẫn khóa.

Dữ liệu: 96.106 train / 5.332 validation / 5.362 test, chia nguyên bệnh nhân. [Giao thức và giới hạn v6](PROTOCOL_V6.md); [hướng dẫn Tiến](TIEN_KAGGLE_RUNBOOK.md). Không resume checkpoint v3/v4/v5 trên v6. Hướng dẫn trước v6 được giữ trong docs/archive để tái lập run cũ.
