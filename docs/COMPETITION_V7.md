# Kế hoạch v7 — validation rồi train toàn bộ và nộp Kaggle

Phát hành 06/12/2026 theo yêu cầu mới. Không giữ test nội bộ. **Development: 96.067 dòng train / 10.733 validation**, tách 1.755/195 bệnh nhân. **Full fit: đủ 106.800 dòng có nhãn / 1.950 bệnh nhân**, bao gồm những dòng từng làm validation, số epoch được chốt từ development. Test đánh giá cuối là test ẩn của Kaggle.

Chỉ train trên train.csv có nhãn, không train trên test.csv. “Toàn bộ dữ liệu” ở đây là toàn bộ dòng có nhãn; pipeline 2D hiện dùng Kaggle spectrogram, không tự nhận là đã học thêm nhánh EEG thô.

## Notebook và phân công

| Tệp | Thành viên | Backbone |
|---|---|---|
| 00_shared_hms_pipeline.ipynb | Mẫu chung | Chọn MODEL_NAME, mặc định check |
| 01_tien_small_cnn.ipynb | Tiến | Small CNN |
| 02_nhuong_resnet18.ipynb | Nhương | ResNet-18 |
| 03_thao_efficientnet_b0.ipynb | Thảo | EfficientNet-B0 |
| 04_manh_efficientnetv2_b3.ipynb | Mạnh | tf_efficientnetv2_b3.in1k |
| 05_kien_convnext_tiny.ipynb | Kiên | ConvNeXt-Tiny |
| 06_tien_efficientnet_b2.ipynb | Tiến — thử thêm | EfficientNet-B2 |

Đường dẫn cũ 03_tien_efficientnet_b2.ipynb là bản giống 06 để không làm hỏng link đã gửi. Phân công gốc giữ nguyên. Notebook v6 được lưu nguyên trong notebooks/archive; không resume weights/optimizer v6 sang v7.

## Chạy tiện nhất: MODE='all'

Notebook thành viên mặc định all: một lần Run All tự chạy development, kiểm tra reload, lấy best_epoch rồi khởi tạo model mới để train đủ dữ liệu. Sau full fit, sinh submit_ready.ipynb và xuất thử public submission nếu có test.csv. Cell cuối giữ đánh giá development và đóng ZIP cả hai stage. Không đổi loss/mapping/khoa học đánh giá so với cách tách phiên.

Import submit_ready.ipynb thành notebook mới, Add Input output train + HMS, GPU ON và Internet OFF để nộp. Phiên này chỉ suy luận; public preview một dòng của phiên train không thay cho Kaggle chấm test ẩn. Nếu thiếu thời gian/quota cho hai lượt train, dùng cách tách phiên dưới đây. [Hướng dẫn từng thao tác, resume và bàn giao](KAGGLE_SETUP.md).

[Kiểm tra bản chạy gộp](../reports/competition_v7_one_run_20261206/REPORT_VI.md): đã kiểm dữ liệu, điều phối và notebook suy luận sinh sẵn; chưa train model tại máy điều phối.

## Cách tách phiên khi cần

1. **MODE='develop'**: gắn HMS, bật GPU. Train 90%, validation 10% nguyên bệnh nhân. Validation mỗi epoch, KL thuần trên mọi mẫu validation; early stopping patience 4, tối đa 15 epoch. Lưu best.pt, last.pt, log, từng thành phần loss, CSV dự đoán và đánh giá. Nạp model mới từ best.pt, kiểm lại toàn bộ dự đoán validation. Lưu version/output khi xong.
2. **MODE='full_train'**: gắn output develop làm Input. Giữ nguyên recipe/model/seed, đặt DEVELOPMENT_RUN_DIR nếu không tự tìm được đúng một run. Tự lấy best_epoch từ config development. Khởi tạo model mới (ImageNet nếu recipe đó dùng pretrained), **không tiếp tục dev weights**, train đủ mọi dòng train.csv trong mỗi epoch, không early stop theo validation đã đưa vào train. Lưu final.pt và checkpoint resume. Có kiểm tra số dòng thực tế; xuất full_fit_summary.json. Lưu version/output.
3. **MODE='submit'**: gắn output full_train, tắt Internet. FULL_RUN_DIRS trỏ tới thư mục chứa final.pt/config/artifact_manifest, hoặc tự tìm đúng một full run của model. Notebook chỉ nạp weights, đọc test.csv hiện tại, suy luận, kiểm ID/schema/xác suất, sinh **/kaggle/working/submission.csv**. Save Version rồi Submit/Late Submission nếu tài khoản được phép. Không tự nộp bài hoặc chấp nhận rules thay người dùng.

Cuộc thi chính thức kết thúc năm 2024; trang công khai hiện có mục Late Submission, quyền nộp thực tế tùy tài khoản. Đây là code competition, quy định notebook tối đa 9 giờ và Internet tắt khi submit. Vì vậy tách train và inference; không đặt MODE all/develop/full_train trong version đem nộp.

MODE='check' chỉ đọc dữ liệu và 32 cửa sổ train/validation, không tạo model hoặc optimizer. Notebook không dùng tên MODE để đánh giá chất lượng: chỉ có output thật từ model mới là kết quả thực nghiệm.

## Thành phần tham khảo các giải pháp mạnh

- Full spectrogram 600 giây và vùng trung tâm khoảng 50 giây, chuẩn hóa riêng rồi resize vùng ngắn và ghép thành **8 kênh 100×300**. Đây là thiết kế đa tỷ lệ của nhóm, không phải thêm EEG thô hoặc tái lập chính xác công thức của một đội khác.
- **Bảng chính chỉ khác backbone:** USE_PRETRAINED=False cho tất cả, cùng mapping, preprocessing, augmentation, loss, optimizer, batch 16, seed và schedule. pipeline_contract.json lưu hash recipe/runtime/split phải giống nhau giữa thành viên. Số epoch full được chọn bởi cùng quy tắc best validation epoch, có thể khác nhau theo model. USE_PRETRAINED=True cho timm là ablation riêng, không trộn vào bảng chính với Small CNN ngẫu nhiên.
- Train-only time/frequency masking, xác suất 0,5, tối đa 30 bin thời gian và 10 bin tần số. Không mask validation/test, không đảo trục thời gian/tần số tùy tiện.
- AMP CUDA/GradScaler, gradient clipping, AdamW, cosine learning rate trên budget 15 epoch; full fit dùng cùng schedule tới epoch đã chọn. Checkpoint giữ scaler/scheduler/optimizer/RNG. Không đổi AMP/device precision khi resume.
- Giữ **hybrid KL + 0,10 CE + 0,05 Focal** theo yêu cầu trước đó, auxiliary gate ≥10 phiếu và q(consensus)≥0,8. Soft CE chỉ ghi riêng. LOSS_MODE='kl' là ablation có protocol riêng; phần hybrid này chưa có bằng chứng tốt hơn KL trên HMS. Early stopping luôn bằng KL thuần, không dùng tổng hybrid loss.
- Có ensemble xác suất: FULL_RUN_DIRS có nhiều full-model folders, ENSEMBLE_WEIGHTS=None thì bằng nhau. Chốt danh sách/trọng số bằng development, không chỉnh bằng điểm test. Từng model được nạp và giải phóng tuần tự để hạn chế VRAM. Không coi năm model chạy riêng là ensemble khi chưa kết hợp dự đoán.

Không sao chép nguyên hệ thống multimodal, pseudo-label/noisy student, DINOv2/Mamba, nhiều seed/fold hoặc curriculum lọc high-vote thành tuyên bố đã tái lập. Yêu cầu full data được giữ: không bỏ dòng ít phiếu trong phase full. Các hướng đó cần thí nghiệm và dữ liệu/weights riêng.

## Điều kiện chạy và offline

Torch/torchvision phải tương thích; các backbone timm cần timm. Phiên train có Internet để tải ImageNet weights (nếu USE_PRETRAINED=True); phiên submit luôn tạo kiến trúc với pretrained=False rồi load final.pt, không tải pretrained weights. Có thể đặt EXPORT_TIMM_WHEEL=True trong phiên train để lưu đúng wheel timm. Nếu môi trường submit thiếu timm, gắn wheel và đặt OFFLINE_WHEEL_DIR; cài --no-index/--no-deps, không truy cập Internet. Các dependencies của wheel vẫn phải có sẵn, không tự hứa mọi image Kaggle đều giống nhau.

Notebook dùng một GPU và batch 16 mặc định; không tự bật DDP dù Kaggle báo có hai GPU. Không đảm bảo thời gian train hoặc VRAM cho mọi image/thư viện. Các tham số khác phải giữ giống nhau khi tổng hợp bảng chính. Không giảm batch hoặc input riêng mà không ghi lại recipe.

## Bằng chứng và output

Mapping development dùng val-patients đã khóa của v5, nhưng fold 0 cũ nay thuộc development train; không có test nội bộ bị bỏ quên. Checksum mapping 097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c. Manifest v7 đổi protocol/ngữ nghĩa để checkpoint cũ bị từ chối. Full loader lấy toàn bộ frame, drop_last=False; metadata và mapping được kiểm tra trước train.

Train và validation đều có đủ sáu lớp, phân bố nhãn gần nhau; điều đó không chứng minh toàn bộ phân bố tín hiệu giống hệt nhau hoặc bảo đảm model không overfit. Validation theo bệnh nhân vẫn cần để quan sát khả năng khái quát hóa. [Biên bản kiểm tra bản phát hành](../reports/competition_v7_20261206/REPORT_VI.md) ghi phạm vi đã kiểm tra và phần cần chạy thật trên Kaggle.

- Development có evaluation/summary.csv, per_class.csv, confusion matrices, learning curve, predictions_val.csv và reload_verification.json. Đây là số để phân tích lỗi/tổng hợp.
- Full fit có train_rows=106800, validation_rows=0, training_scope=all_labeled_rows, final.pt, last.pt, history, development_selection.json và full_fit_summary.json. **Không có điểm validation độc lập cho model full-fit**; không lấy dự đoán trên val cũ của model này rồi báo như held-out.
- Submission có 7 cột đúng thứ tự eeg_id và 6 vote, đủ ID từ test.csv mới, xác suất hữu hạn, không âm, tổng hàng bằng 1. Không cắt theo sample_submission một dòng nếu Kaggle chỉ thay test.csv khi chấm. submission_manifest.json ghi hash CSV, checkpoint, số dòng và model ensemble. Không có nhãn/accuracy/confusion matrix test ẩn.
- Mỗi phiên có ZIP, bundle manifest và SHA256 để tải, gồm runtime_pipeline.py tự chứa code, recipe, split, trọng số và log. Không đưa raw Parquet vào ZIP kết quả.

V7 chưa được train model trong lần tạo notebook. Kiểm thử local chỉ kiểm dữ liệu/tính toán/đường đi phần mềm; mẫu logits cố định trong unit tests không phải kết quả HMS. Đánh giá đầy đủ train, AMP, pretrained và inference từ weights thật sẽ được tạo khi nhóm chạy trên Kaggle.

## Bản sửa giới hạn source Kaggle và debug

Notebook cũ khoảng 1,14 MB không commit được trên Kaggle; bản nén đầu tiên khoảng 855 KB nhưng ít cell và khó đọc. **Bản 07/12/2026 có 62 cell, khoảng 344 KB**, hiện trực tiếp toàn bộ code xử lý/loss/model/train/evaluation. Chuỗi fold 106.800 phần tử theo label_id tăng dần thay cho việc nhúng lặp ID đã có trong train.csv. Phải kiểm hash toàn bộ metadata trước, phục hồi CSV và khớp chính xác SHA256 cũ mới được dùng; không đổi bệnh nhân hay label nào giữa train/val.

Chỉ bản sidecar nguồn dùng bàn giao và notebook submit dự phòng được nén; notebook chính không thực thi runtime nén. Builder vẫn từ chối nếu file JSON, JSON escape ASCII, tổng cell source hoặc code source đạt 900.000 byte, kiểm cả submit_ready.ipynb. MODE all, development/fresh full fit, loss, optimizer, checkpoint/resume và đánh giá giữ nguyên. Logger có retry ngắn khi Windows tạm khóa file JSON, không đổi quá trình học.

notebook.log/notebook_events.jsonl/notebook_status.json ghi cả lỗi import/runtime, chuẩn bị dữ liệu, workflow và đánh giá; environment.json ghi version package. Từng stage vẫn có run.log/events.jsonl/history.csv/config.json; lỗi sample ghi label_id/eeg_id/spectrogram_id/offset cùng traceback. best.pt/final.pt chỉ có weights, last.pt giữ model/optimizer/scaler/scheduler/RNG để resume; ghi final.pt bằng thao tác thay file nguyên tử. File ZIP cuối chứa log, contract, đánh giá và trọng số.

Default pretrained đã đổi để đúng yêu cầu chỉ khác backbone. Không resume checkpoint pretrained cũ với default False; muốn tiếp tục run cũ phải giữ đúng recipe True và ghi riêng là ablation. Không hứa việc nén source làm đủ thời gian GPU hoặc cải thiện điểm model.
