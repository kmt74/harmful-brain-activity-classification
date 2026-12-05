# Tiến chạy Small CNN trên Kaggle — v5

**Bước tiếp theo:** [kế hoạch v5](NEXT_STEPS_V5.md). Giữ output v3/v4 với notebook archive; v5 train mới từ đầu.
Để nộp lấy điểm test ẩn, dùng [02_tien_kaggle_inference.ipynb](../notebooks/02_tien_kaggle_inference.ipynb) sau khi có trọng số đã train xong. Notebook inference hỗ trợ cả v3/v4/v5 và không tự gửi bài.


Dùng [01_tien_small_cnn.ipynb](../notebooks/01_tien_small_cnn.ipynb). Notebook độc lập, đã có model và train loop; không cần clone repo hoặc cài timm.

**Bản cập nhật kiểm tra dữ liệu 03/12/2026:** cả notebook 00 và 01 tự đọc lại 64 cửa sổ train/validation trước khi train, đối chiếu hash nguồn, nhãn theo ID, shape/mask và công thức KL; kiểm tra 63 tiêu chí metadata. Kết quả nằm trong `data_preflight.json`, `preflight_metadata_checks.csv`, `preflight_id_checks.csv`, `preflight_window_checks.csv`. Hash chuẩn hóa chỉ để đối chiếu vì có thể khác số học giữa CPU/NumPy; hash nguồn thô phải khớp. Không đọc tín hiệu test ở bước này.

Muốn chạy kiểm tra trước: đặt `RUN_TRAIN=False`, `RUN_FINAL=False`, `RELOAD_RUN_DIR=None`. Chế độ này **không tạo/chạy Small CNN hoặc optimizer**, không xuất điểm model/trọng số. Để train trên Kaggle sau khi kiểm tra, đặt lại `RUN_TRAIN=True` và bật GPU. Bản 01 phát hành vẫn mặc định `RUN_TRAIN=True`; bản 00 mặc định False để từng người triển khai backbone.

1. Tải file notebook về, mở Kaggle và chọn Import Notebook / Upload Notebook.
2. Add Input competition **HMS – Harmful Brain Activity Classification**. Cần thấy `train.csv` và `train_spectrograms/`. Nếu chưa có quyền, làm theo [hướng dẫn dữ liệu](KAGGLE_SETUP.md), chấp nhận rules bằng tài khoản của mình. Không upload ZIP 19 GB.
3. Chọn GPU trong Settings / Session options. Giữ mặc định `RUN_TRAIN=True`, `DEMO_MODE=False`, `CREATE_SPLIT=False`, `RUN_FINAL=False`, `UNLOCK_TEST=False`.
4. Save Version và chạy toàn bộ cell. Notebook tự khôi phục mapping chung, kiểm tra dữ liệu, chạy thử forward/backward rồi train tối đa 15 epoch; early stopping patience 4 theo KL validation.
5. Khi hoàn tất, tải `/kaggle/working/tien_small_cnn_v5/tien_small_cnn_outputs.zip` trong Output. Gửi ZIP và URL/version notebook cho nhóm.

Model gồm ba khối Conv 16/32/64 + GroupNorm + ReLU + MaxPool, global average pooling và Linear 6 logits: **24.230 tham số**, khởi tạo ngẫu nhiên. Dùng cùng split, preprocessing, KL loss và AdamW với các thành viên khác. Train 85.410 mẫu, validation 10.733, test 10.657; tách theo bệnh nhân. Chưa có điểm HMS được điền sẵn.

`train_kl` là loss online lúc trọng số thay đổi qua các batch, còn `val_kl` được đo sau epoch; không coi đây là hai phép đo tại cùng checkpoint. Split v5 đạt ngưỡng metadata nhưng còn chênh lệch đặc trưng tín hiệu, không cam kết validation loss giảm. Log cũ nhóm gửi thuộc v3; v5 phải train mới. Xem [kiểm tra chỉ dữ liệu/code](../reports/data_pipeline_check_20261203/REPORT_VI.md).

Cell cuối xuất `results_summary.csv`, `TIEN_RUN_REPORT.md`, KL, macro-F1, balanced accuracy, metric từng lớp, confusion matrix và learning curve. ZIP kèm cấu hình, code model, `best.pt`, `last.pt`, history và validation predictions. Đây là đánh giá validation; test vẫn khóa đến khi nhóm chốt cả năm model.

## Log và trọng số được lưu

Trong thư mục run `small_cnn_seed42_v5_development/`:

| File | Nội dung |
|---|---|
| `run.log` | Console train, cấu hình, thông báo resume và traceback khi lỗi; append qua các phiên. |
| `events.jsonl` | Dấu thời gian UTC cho bắt đầu/kết thúc/lỗi/resume; **mọi batch** có loss, learning rate, gradient norm, số mẫu, thời gian; mỗi epoch có metric và trạng thái early stopping. |
| `history.csv` | Mỗi epoch: train/validation KL, validation macro-F1, balanced accuracy, accuracy, số mẫu, lr, thời gian và đỉnh bộ nhớ GPU. |
| `config.json` | Model/seed/protocol, checksum split/metadata, số tham số, GPU, Python/CUDA/cuDNN và phiên bản thư viện, best/last epoch, thời gian, lý do dừng. |
| `best.pt` | Trọng số model có KL validation thấp nhất; nạp để dự đoán hoặc đánh giá lại. |
| `last.pt` | Checkpoint atomic của epoch hoàn tất gần nhất: model hiện tại, optimizer, RNG/loader, history, patience, best model và dự đoán tốt nhất; dùng để tiếp tục train. |
| `run_status.json` | `running`, `completed`, `failed` hoặc `interrupted`; lỗi có ghi checkpoint đã có hay chưa. |
| `reload_verification.json` | Kết quả nạp model mới từ `best.pt`, chạy lại **toàn bộ validation**, đối chiếu dự đoán với CSV đã lưu; không đọc test. |
| `artifact_manifest.json` | SHA-256 và kích thước tệp của run sau khi hoàn tất/export. |

`PROGRESS_EVERY=200` chỉ giảm số dòng in trên console; file `events.jsonl` vẫn ghi từng batch. Tên run đổi theo `RUN_TAG`. Log của epoch bị ngắt được giữ trong timeline; `history.csv` chỉ chứa các epoch đã hoàn tất, lấy lại từ `last.pt` khi resume.

ZIP còn có `small_cnn.py`, `reload_weights.py`, `preprocessing.json`, hướng dẫn nạp lại và `reproducibility/` chứa mapping/manifest split chung. `bundle_manifest.json` ghi checksum mọi file trong ZIP; `tien_small_cnn_outputs.zip.sha256` nằm cạnh ZIP để kiểm tra bản tải về. Notebook đọc lại ZIP và kiểm tra CRC trước khi thông báo bàn giao.

## Tiếp tục khi phiên Kaggle bị ngắt

Sau mỗi epoch hoàn tất, notebook lưu `last.pt` gồm model, optimizer và trạng thái ngẫu nhiên. Nếu ngắt giữa epoch, epoch đó sẽ chạy lại từ checkpoint trước. Cần lưu được output của phiên trước; nếu chưa hoàn tất epoch đầu thì chưa có checkpoint để tiếp tục.

Trong phiên mới, Add Input output của phiên cũ. Đặt `RESTORE_RUN_DIR = Path("/kaggle/input/<output-cu>/.../small_cnn_seed42_v5_development")`, trỏ đúng thư mục có `last.pt`, giữ nguyên cấu hình rồi Run All. Checkpoint được sao chép sang thư mục working và đối chiếu model/seed/protocol/checksum trước khi chạy tiếp. Khi cùng run đã hoàn tất, notebook nạp lại checkpoint tốt nhất và xuất báo cáo. Muốn chạy lại từ đầu, đổi `RUN_TAG`, chẳng hạn `"v2"`; giữ toàn bộ run để báo cáo, không chọn run bằng điểm test.

Checkpoint được ghi qua tệp tạm rồi thay tên. Nếu phiên bị dừng cưỡng bức khi manifest chưa được cập nhật, trạng thái `running` cho phép khôi phục từ `last.pt` atomic và kiểm tra cấu hình nhúng trong checkpoint. Sự kiện này được ghi vào log. Trọng số tốt nhất/history/CSV được khôi phục từ cùng checkpoint để tránh lẫn tệp của một epoch đang ghi dở. Resume đã kiểm tra khớp trên CPU; khả năng lặp lại số học trên GPU còn phụ thuộc GPU, CUDA và phiên bản thư viện, nên cần giữ lại `config.json` của mọi phiên.

## Chỉ nạp lại để đánh giá, không train

Add Input output cũ, đặt `RUN_TRAIN=False` và `RELOAD_RUN_DIR=Path("/kaggle/input/<output-cu>/.../small_cnn_seed42_v5_development")`. Giữ đúng seed, model và split; Run All. Chế độ này cần `best.pt`, `config.json`, `history.csv`, `predictions_val.csv` cùng manifest nếu có; không cần optimizer/`last.pt` để nạp trọng số. Notebook so lại toàn bộ validation và xuất báo cáo/ZIP mới. Test vẫn khóa. Có thể đặt `REQUIRE_GPU=False` để kiểm tra lại trên CPU, sẽ chậm hơn.

Sau khi giải nén ZIP, có thể nạp model độc lập bằng:

```bash
python reload_weights.py --run-dir small_cnn_seed42_v5_development
python reload_weights.py --run-dir small_cnn_seed42_v5_development --tensor inputs.pt --output probabilities.csv
```

`inputs.pt` phải là Tensor float32 `(B,4,100,300)` đã qua đúng preprocessing chung, không phải Parquet hoặc tín hiệu thô. Script nạp `best.pt` với `weights_only=True`, kiểm tra kiến trúc/checksum và đặt `eval()`/`no_grad()`; không cập nhật trọng số. Với HMS thô, dùng chế độ `RELOAD_RUN_DIR` của notebook để giữ nguyên preprocessing. CPU là mặc định của script; thêm `--device cuda` nếu cần.

## Trạng thái kiểm chứng

Đã kiểm tra forward/loss/backward với batch HMS thật trên CPU và kiểm tra luồng train/đánh giá/đóng gói bằng fixture tổng hợp. Bộ kiểm thử gồm kiểm tra resume cho trọng số, history và dự đoán khớp chính xác với chạy liền mạch. Chưa train đầy đủ HMS trên GPU; kết quả thực nghiệm sẽ được tạo khi Tiến chạy notebook trên Kaggle. Không sử dụng số liệu fixture tổng hợp trong báo cáo môn học.
