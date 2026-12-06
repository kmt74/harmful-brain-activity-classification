# Sửa lỗi source Kaggle và kiểm tra pipeline — 06/12/2026

Nguyên nhân: notebook Mạnh cũ **1.137.504 byte**, vượt giới hạn source 1 MB hiển thị trong ảnh lỗi. Mapping nhúng chiếm 728.064 ký tự base64; runtime bị lặp, và notebook submit lại được nhúng nguyên văn. Bản sửa nén runtime một lần, kiểm SHA trước thực thi và nén notebook submit. Không sửa 106.800 mapping ID hoặc checksum.

## Kích thước và khả năng import

| Notebook | Byte file bàn giao | Kiểm tra |
|---|---:|---|
| 00_shared_hms_pipeline.ipynb | 854543 | PASS |
| 01_tien_small_cnn.ipynb | 854475 | PASS |
| 02_nhuong_resnet18.ipynb | 854477 | PASS |
| 03_thao_efficientnet_b0.ipynb | 854487 | PASS |
| 04_manh_efficientnetv2_b3.ipynb | 854509 | PASS |
| 05_kien_convnext_tiny.ipynb | 854481 | PASS |
| 06_tien_efficientnet_b2.ipynb | 854531 | PASS |

Builder từ chối nếu file JSON, JSON escape ASCII, tổng source hoặc code source đạt 900.000 byte; kiểm cả submit_ready.ipynb. Có headroom dưới 1.000.000 byte. Link B2 cũ giống byte với bản 06. Không có output trong notebook bàn giao. Đây là kiểm tra kích thước source tại máy điều phối, không phải biên nhận Kaggle đã commit thành công.

## Chỉ khác backbone trong bảng chính

Tất cả mặc định **USE_PRETRAINED=False**, cùng preprocessing 8 kênh, split, hybrid loss, batch 16, seed 42, optimizer, cosine schedule, augmentation và early stopping KL patience 4. Số epoch full lấy best_epoch theo cùng quy tắc, có thể khác theo backbone. Tên người/model là hai phần cấu hình khác nhau; mẫu 00 mặc định check thay vì all.

Cả bảy notebook đã chạy hết MODE check bằng **thực thi từng cell inline** trên dữ liệu thật, trong namespace riêng; chặn khởi tạo nn.Module và optimizer. Mỗi notebook kiểm 32 cửa sổ. Hash protocol/runtime/split phát sinh sau thực thi giống nhau. Development 96.067/10.733 dòng, không trùng bệnh nhân; full fit vẫn lấy đủ 106.800 dòng. Không dùng việc kiểm nhãn để tuyên bố phân phối tín hiệu giống hệt nhau.

Pretrained True cho timm là ablation riêng; không trộn với bảng chính. Run pretrained cũ chỉ resume khi giữ đúng recipe True. Bản sửa không hứa chất lượng của random initialization tương đương các giải pháp dùng pretrained.

## Trọng số và debug

- notebook.log, notebook_events.jsonl, notebook_status.json và environment.json ghi từ bootstrap runtime, asset, data/workflow đến đánh giá. Exception được lưu traceback và re-raise, không nuốt lỗi. Có xử lý lỗi đóng ZIP.
- Mỗi stage giữ run.log/events.jsonl/history.csv/config.json. pipeline_contract.json lưu hash recipe/runtime/split để nhóm đối chiếu.
- Lỗi sample có label_id/eeg_id/spectrogram_id/offset và nguyên nhân gốc.
- best.pt/final.pt chứa trọng số; last.pt giữ optimizer, scheduler, scaler và RNG để resume. final.pt được ghi qua temp rồi replace. Kiểm thử lỗi serialization xác nhận file cũ còn nguyên.
- ZIP cuối chứa checkpoint/log/đánh giá/contract và submit_ready.ipynb; không chứa dữ liệu Parquet.

## Phạm vi xác minh

**49 kiểm thử qua**, bỏ chọn một test train mạng. Đã kiểm notebook submit sinh sẵn bằng logits cố định và ID test động; kiểm điều phối all/evaluation/ZIP bằng callback Python, không chạy model. Chưa train, chưa khởi tạo backbone và chưa inference bằng trọng số thật; CUDA/VRAM, dependency thực tế và commit Kaggle phải xác nhận khi nhóm chạy. Một lần khởi động kernel Jupyter local không hoàn tất nên không được dùng làm bằng chứng; kiểm tra cell inline đã hoàn thành.

[Bằng chứng chi tiết](validation.json), [hướng dẫn cập nhật](../../docs/KAGGLE_SETUP.md).
