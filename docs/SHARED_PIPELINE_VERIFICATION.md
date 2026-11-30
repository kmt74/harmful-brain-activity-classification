# Kiểm chứng notebook chung

Ngày kiểm tra 30/11/2026. Môi trường cục bộ Windows, Python 3.12.7, torch 2.15.0 CPU.

## Đã kiểm tra

- `python -m pytest -q`: **20 passed**. Bao gồm test scaffold gốc, preprocessing của nhánh TV3 và các test giao thức mới.
- Split bệnh nhân độc lập; nạp lại không đổi khi đảo thứ tự metadata; nhập fold có sẵn; phát hiện ID/nhãn/offset/phiếu sai và mapping rò rỉ.
- Bắt lỗi checksum, thiếu checksum pin của thành viên và metadata thay đổi; không ghi đè mapping đã đóng băng.
- Batch `(B,4,100,300)` và soft target khớp `label_id`; KL có gradient hữu hạn; gradient Soft CE bằng gradient KL.
- Train development một epoch bằng model tuyến tính nhỏ trên đầu vào tổng hợp. Thay nhãn test không làm đổi validation predictions.
- API từ chối test khi chưa mở khóa, từ chối checkpoint development cho test, yêu cầu số epoch final và chặn mở test lần hai trong cùng run.
- Fit final một epoch và kiểm tra đầu ra test **chỉ trên fixture tổng hợp** để xác nhận nhánh mã. Không phải kết quả HMS.
- `python scripts/check_shared_notebook.py`: **PASS**, 25 cell, 13 code cell được thực thi trong kernel riêng và thư mục không chứa repo. Không clone/import package của dự án để notebook chạy.
- Notebook chạy toàn bộ đường chuẩn bị, audit mẫu, hình, batch/loss/prior trên 180 đoạn tổng hợp của 90 bệnh nhân. Đường chạy notebook giữ `RUN_TRAIN=False`, `RUN_FINAL=False` và không đánh giá test.
- Hai hình được mở và kiểm tra trực quan. Bản notebook bàn giao không lưu output tổng hợp, giữ `DEMO_MODE=False` và yêu cầu gắn HMS thật.
- `git diff --check`: không có lỗi khoảng trắng.

Các cảnh báo thư viện matplotlib/SciPy là deprecation; cảnh báo chênh phân phối xuất hiện đúng trên fixture nhỏ. Chúng không phải metric dữ liệu HMS.

## Chưa kiểm tra

Chưa có train.csv/Parquet HMS thật trong checkout. Chưa tạo split thật, chưa audit toàn bộ HMS, chưa triển khai hay train năm backbone, chưa đánh giá KL/F1 thật và chưa đo GPU. Chưa xác minh weights/nguồn tiền huấn luyện của các mô hình mở rộng trong báo cáo khảo sát.

## Lệnh chạy lại

```powershell
python -m pip install -e '.[dev,deep]'
python -m pip install nbformat nbclient ipykernel
python -m pytest -q
python scripts/check_shared_notebook.py
```

Đầu ra QA nằm trong `runs/shared_notebook_qa/`, bị Git bỏ qua. Không dùng các CSV/hình QA làm số liệu BTL.
