# Notebook chi tiết, giữ nguyên chức năng — 07/12/2026

Bản 9 cell nén trước đó khó đọc. Bản mới có **62 cell (30 code + 32 Markdown)**, hiện trực tiếp hàm xử lý dữ liệu, loss, backbone, checkpoint, vòng train và đánh giá. Có mục riêng cho mỗi bước chạy; MODE all vẫn Run All một lần.

## Bằng chứng giữ luồng cũ

- So sánh AST toàn bộ src/hms_eeg/shared_protocol.py với commit fa2b5dc: mọi định nghĩa cũ **giống nhau**, chỉ thêm helper phục hồi encoding mapping gọn. Không sửa optimizer/lr/batch/seed/loss/early stopping/train loop/evaluation.
- AST cell cấu hình của cả 7 notebook giống bản trước; MODE, model assignment và USE_PRETRAINED=False giữ nguyên.
- Protocol hash và SHA256 CSV mapping đầy đủ giữ nguyên. Runtime hash thay đổi vì thêm helper khôi phục; không phải thay phương pháp học.
- Chuỗi fold uint8 106.800 phần tử được nhúng thay việc lặp lại ID trong train.csv. Trước khi dùng, kiểm metadata hash, sắp label_id, tái tạo CSV và kiểm checksum cũ từng byte. Kiểm thử xáo metadata vẫn phục hồi đúng; sửa fold, thiếu phần tử hoặc đổi nhãn đều bị từ chối, không ghi đè CSV cũ.
- Vẫn development ~90/10 theo bệnh nhân → KL early stopping → reload/đánh giá → khởi tạo mới → full fit 106.800 dòng → final.pt → public preview và submit_ready.ipynb. Vẫn có best.pt/last.pt/final.pt, optimizer/scaler/scheduler/RNG, log và ZIP.

## Kiểm tra

**51 kiểm thử qua**, bỏ một fixture train mạng. Bao gồm điều phối từng cell bằng đối tượng Python, offline inference bằng logits cố định, ZIP, log/traceback và atomic checkpoint. Thêm retry ngắn cho file JSON bị Windows khóa tạm thời; không đổi quá trình học.

Cả 7 notebook thực thi hết MODE check trên dữ liệu thật bằng executor inline, chặn tạo nn.Module/optimizer, 32 cửa sổ mỗi notebook. Mapping phục hồi đúng checksum, patient overlap=0, effective protocol/runtime/split cùng nhau giữa thành viên. Notebook chính và submit sinh sẵn đều dưới budget 900 KB. Chưa train model hoặc kiểm GPU/commit thật trên Kaggle.

| Notebook | Cell | Byte file | Check |
|---|---:|---:|---|
| 00_shared_hms_pipeline.ipynb | 62 | 344131 | PASS |
| 01_tien_small_cnn.ipynb | 62 | 344067 | PASS |
| 02_nhuong_resnet18.ipynb | 62 | 344027 | PASS |
| 03_thao_efficientnet_b0.ipynb | 62 | 344032 | PASS |
| 04_manh_efficientnetv2_b3.ipynb | 62 | 344076 | PASS |
| 05_kien_convnext_tiny.ipynb | 62 | 344004 | PASS |
| 06_tien_efficientnet_b2.ipynb | 62 | 344087 | PASS |

[Bằng chứng chi tiết](validation.json), [hướng dẫn chạy](../../docs/KAGGLE_SETUP.md).
