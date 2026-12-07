# Cả nhóm chạy HMS trên Kaggle — hướng dẫn đầy đủ

Bản cập nhật 06/12/2026 có **MODE="all"**: một lần Run All tự chạy development → chọn epoch → khởi tạo model mới → train toàn bộ → xuất thử submission. Mọi người không cần đổi MODE giữa hai lần train. Lần nộp chính thức dùng file **submit_ready.ipynb** được sinh sẵn và chỉ chạy suy luận.

**Bản dễ đọc 07/12/2026 có 62 cell / khoảng 344 KB**, không còn nạp toàn bộ code từ chuỗi nén. Các hàm và vòng train hiện trực tiếp; chỉ payload mapping và bản sidecar/submit dự phòng còn nén. Source/file submit vẫn dưới budget 900 KB; mapping khôi phục phải khớp checksum cũ. Bảng chính đặt USE_PRETRAINED=False cho mọi người để chỉ khác backbone.

Các mục trong notebook: 1 cấu hình; 2 thư viện/log; 3–8 nhãn/metric/preprocessing/loss/dataset/backbone/loader; 9–15 kiểm split, protocol, checkpoint và code train/evaluation chung; 16–21 mapping, dữ liệu thật, audit, preflight và prior; 22–23 development/reload; 24–25 chọn epoch/full fit; 26 tạo file nộp; 27 inference; 28 đánh giá cuối và ZIP. MODE all vẫn Run All một lần; các guard theo MODE quyết định cell nào thực thi.

Một phiên all cần đủ thời gian/quota GPU cho cả hai giai đoạn. Chưa đo thời gian của các model; nếu không đủ thì dùng cách tách phiên ở phần dưới. Không gộp việc train vào phiên nộp Kaggle: test công khai chỉ là ví dụ, còn khi chấm Kaggle chạy lại notebook trên test ẩn, Internet tắt và có giới hạn thời gian theo trang cuộc thi.

## 1. Chọn đúng notebook

| Người | File cần import | Model chính |
|---|---|---|
| Tiến | 01_tien_small_cnn.ipynb | Small CNN |
| Nhương | 02_nhuong_resnet18.ipynb | ResNet-18 |
| Thảo | 03_thao_efficientnet_b0.ipynb | EfficientNet-B0 |
| Mạnh | 04_manh_efficientnetv2_b3.ipynb | EfficientNetV2-B3 |
| Kiên | 05_kien_convnext_tiny.ipynb | ConvNeXt-Tiny |

00_shared_hms_pipeline.ipynb là mẫu kiểm tra chung, mặc định MODE="check" nên không train. Bản 06 EfficientNet-B2 chỉ để Tiến thử thêm. Không dùng notebook inference 02_tien_kaggle_inference.ipynb cũ cho model v7.

## 2. Chuẩn bị tài khoản và dữ liệu

1. Đăng nhập Kaggle. Mở [HMS competition](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification), đọc/chấp nhận điều kiện nếu tài khoản được yêu cầu. Cuộc thi đã kết thúc; quyền truy cập/late submission tùy tài khoản. Nếu chỉ cần chạy và báo cáo development, vẫn cần quyền đọc dữ liệu.
2. Tạo Notebook, chọn **Import Notebook / Upload .ipynb** rồi tải đúng file theo tên người. Tên nút có thể thay đổi theo giao diện Kaggle. Có thể import từ GitHub nếu giao diện hỗ trợ; không cần clone repo trong notebook.
3. **Add Input / Add Data** → tìm competition HMS và thêm dữ liệu của cuộc thi. Không cần tải ZIP 19 GB từ máy lên working.
4. Kiểm tra Input có train.csv, train_spectrograms/, test.csv và test_spectrograms/. Notebook 2D dùng Kaggle spectrogram; không cần giải nén train_eegs để chạy các model này.
5. Notebook settings: chọn **GPU**. Bảng chính không tải ImageNet weights; cần Internet trong phiên train nếu phải cài timm hoặc lưu wheel. Notebook hiện dùng một GPU, dù tài khoản được cấp hai GPU.
6. Nếu GPU/Internet bị khóa bởi tài khoản, giải quyết điều kiện tài khoản trên Kaggle trước; REQUIRE_GPU=True sẽ báo lỗi sớm khi train thiếu GPU.

## 3. Phiên train: một lần Run All

Ở cell cấu hình, giữ:

```python
MODE = "all"
DATA_ROOT = None
RESTORE_RUN_DIR = None
RESTORE_DEVELOPMENT_RUN_DIR = None
RESTORE_FULL_RUN_DIR = None
FULL_EPOCHS = None
MAKE_PUBLIC_PREVIEW = True
PACK_OUTPUT = True
```

Notebook thành viên mới đã để MODE="all". Giữ nguyên MODEL_NAME theo file, SEED=42, LOSS_MODE="hybrid", REPRESENTATION="full_plus_center", USE_MASKING=True, USE_AMP=True và **USE_PRETRAINED=False cho tất cả**. Ngoài tên người/backbone, cấu hình mặc định giống nhau. pipeline_contract.json ghi hash protocol/runtime/split: ba hash này phải giống nhau khi tổng hợp bảng chính. Pretrained True cho timm là ablation riêng.

Nếu notebook báo không tìm thấy dữ liệu, mở Input để copy đúng đường dẫn rồi đặt rõ:

```python
DATA_ROOT = Path("/kaggle/input/DUONG_DAN_THUC_TE_CHUA_TRAIN_CSV")
```

Đây là ví dụ đường dẫn; dùng thư mục thực có train.csv, không copy nguyên tên minh họa.

Chọn **Save Version → Save & Run All / Run All** để chạy bản lưu và giữ output. Không cần Run All tương tác trước rồi lại chọn Save & Run All trong một phiên sạch, vì việc đó có thể train thêm một lượt. Nếu đã chạy tương tác xong, dùng tùy chọn lưu output hiện có khi giao diện hỗ trợ, hoặc tải ngay ZIP và trọng số trước khi kết thúc session.

Notebook tự thực hiện:

1. Kiểm metadata, mapping bất biến và 32 cửa sổ thật; không tự chia lại dữ liệu theo từng người.
2. **Development:** 96.067 dòng train / 10.733 validation, không trùng bệnh nhân. Validation mỗi epoch, chọn KL thấp nhất, early stopping patience 4, tối đa 15 epoch.
3. Lưu best.pt, dự đoán validation, đánh giá, kiểm lại dự đoán khi reload. Tự lấy best_epoch.
4. Giải phóng model development; **khởi tạo model mới**, không warm-start bằng dev weights. Train đủ **106.800 dòng có nhãn**, số epoch đã chọn. Không dùng validation cũ để early stop model full.
5. Lưu final.pt, last.pt, log và full_fit_summary.json; sinh **submit_ready.ipynb**.
6. Nếu có public test, tạo **/kaggle/working/submission.csv** để kiểm tra xuất file. Public test có thể chỉ một dòng; đây không phải điểm hoặc nhãn test ẩn.
7. Cell cuối hiện bảng/đồ thị đánh giá development và tạo ZIP kết quả. Đợi notebook báo hoàn thành, kiểm tra tab Output.

Trong log, train_objective là hybrid, train_kl là KL thuần. Early stopping theo val_kl. Loss train có augmentation và khác mục tiêu nên không so trực tiếp train_objective với val_kl để kết luận overfit.

## 4. Đã chạy xong thì giữ những gì?

Output nằm dưới **/kaggle/working/hms_v7_TEN_MODEL/**. Ví dụ Tiến là hms_v7_small_cnn/.

| Output | Mục đích |
|---|---|
| TEN_MODEL_v7_all_outputs.zip + .sha256 | Bàn giao toàn bộ kết quả của phiên all |
| submit_ready.ipynb | Notebook đã đặt MODE=submit để nộp |
| TEN_MODEL_seed42_v7_development/ | best.pt, last.pt, config/history/log, predictions_val.csv và evaluation/ |
| TEN_MODEL_seed42_v7_full_all_labeled/ | final.pt, last.pt, config/history/log, development_selection.json |
| full_fit_summary.json | Số dòng train toàn bộ và epoch thực dùng |
| pipeline_progress.json | Giai đoạn đã hoàn thành/đang chạy |
| notebook.log, notebook_events.jsonl, notebook_status.json | Console và traceback từ runtime/dữ liệu/workflow/đánh giá, kể cả lỗi trước train |
| environment.json, pipeline_contract.json | Version package và hash để đối chiếu pipeline chung |
| public_preview_submission.csv | Bản xuất thử public test, nếu có |

Tải ZIP, submit_ready.ipynb và giữ URL **đúng version Kaggle**. Trọng số không đưa lên GitHub. Nếu chỉ tải ZIP về, muốn dùng làm Input cho phiên submit phải giải nén cấu trúc output và tạo Kaggle Dataset riêng tư; gắn Notebook Output trực tiếp thường tiện hơn.

Đánh giá chi tiết thuộc **model development**. Model full đã học cả validation cũ nên không có điểm validation độc lập. Điểm test cuối chỉ có sau khi Kaggle chấm; không có confusion matrix/F1 test ẩn trong file output.

## 5. Phiên nộp: không train lại

1. Từ output phiên train đã lưu, tải **submit_ready.ipynb**. Tạo một Notebook mới bằng cách import file này; nên đặt tên có hậu tố submit.
2. Add Input competition HMS.
3. Add Input → **Notebook Output** (hoặc mục tương đương) → chọn **version train all vừa hoàn thành của chính mình**. Input phải thấy thư mục có final.pt, config.json và artifact_manifest.json. Gắn thư mục/file output đã giải nén, không chỉ gắn một ZIP.
4. Bật GPU, **tắt Internet**. File đã để MODE="submit", không sửa sang all/develop/full_train.
5. Nếu chỉ có đúng một full run đúng model, giữ FULL_RUN_DIRS=[]. Notebook tự tìm.
6. Nếu báo tìm thấy nhiều run hoặc không tìm thấy, copy đường dẫn thư mục chứa trực tiếp final.pt từ Input và đặt rõ:

```python
FULL_RUN_DIRS = [
    Path("/kaggle/input/OUTPUT_DA_GAN/THU_MUC_CHUA_FINAL_PT")
]
```

7. Save Version → Run All. Notebook chỉ nạp final.pt, không tải ImageNet, không đọc train.csv. Kết quả là **/kaggle/working/submission.csv**.
8. Mở version đã hoàn thành và chọn Submit / Submit to Competition / Late Submission nếu tài khoản được phép. Chọn submission.csv khi được hỏi file output. Cuộc thi dạng code sẽ chạy lại notebook trên test ẩn; không chỉ upload CSV một dòng từ phiên train.
9. Chờ trạng thái chấm, lưu URL version, ngày nộp và điểm được hiển thị. Nếu tài khoản không có quyền late submission, không có cách bảo đảm lấy điểm test; nhóm vẫn có đánh giá development để phân tích.

Đường dẫn ví dụ ở trên là chỗ cần thay bằng Input thực tế. Không dùng đường dẫn /kaggle/working/... của phiên train cũ làm FULL_RUN_DIRS trong phiên mới, vì output gắn vào nằm dưới /kaggle/input/....

## 6. Thư viện timm và chế độ offline

Small CNN không cần timm. Các model khác cần torch/torchvision tương thích và timm. Nếu phiên train báo thiếu timm, cài timm trong phiên train có Internet (ví dụ cell `%pip install "timm>=1.0,<2"` trước cell runtime), khởi động lại kernel khi được yêu cầu, rồi chạy từ đầu. Không nâng torch/torchvision tùy tiện giữa train và submit.

Có thể đặt EXPORT_TIMM_WHEEL=True trong phiên train để lưu wheel timm đúng version vào output/wheels/. Phiên submit nếu thiếu timm, gắn wheel đó và đặt:

```python
OFFLINE_WHEEL_DIR = Path("/kaggle/input/OUTPUT_DA_GAN/DUONG_DAN_TOI_WHEELS")
```

Notebook chỉ cài wheel offline bằng --no-index --no-deps. Các dependency khác vẫn phải có sẵn và tương thích; wheel timm không thay thế toàn bộ môi trường. Không bật Internet trong phiên đem nộp để chữa lỗi tải weights.

## 7. Hết thời gian/quota: tách phiên hoặc resume

MODE="all" giảm thao tác, không giảm số lượt tính toán. Nếu không đủ thời gian, dùng hai phiên train tách rời:

- Phiên A: notebook thành viên, MODE="develop". Save Version và giữ output khi xong.
- Phiên B: cùng notebook, MODE="full_train"; Add Input output A. Đặt DEVELOPMENT_RUN_DIR=Path("/kaggle/input/.../THU_MUC_DEVELOPMENT") nếu không tự tìm đúng một run. Giữ recipe, FULL_EPOCHS=None. Chỉ chạy full fit rồi sinh submit_ready.ipynb.
- Phiên nộp: làm như phần 5. Phiên này chỉ suy luận.

Nếu bị ngắt nhưng **đã giữ được output có last.pt**, gắn output đó làm Input. Với từng MODE develop/full_train, dùng RESTORE_RUN_DIR trỏ đúng thư mục run của stage cần tiếp tục. Với MODE all, dùng hai biến riêng:

```python
RESTORE_DEVELOPMENT_RUN_DIR = Path("/kaggle/input/.../THU_MUC_DEVELOPMENT")
RESTORE_FULL_RUN_DIR = Path("/kaggle/input/.../THU_MUC_FULL")  # None nếu full chưa bắt đầu
RESTORE_RUN_DIR = None
```

Giữ model/recipe/seed/AMP, metadata và epoch budget như cũ. Development đã hoàn thành sẽ được nạp lại; full tiếp tục từ epoch hoàn chỉnh gần nhất, epoch bị ngắt sẽ chạy lại. Không đổi precision/device khi resume. Checkpoint stage full không dùng thay checkpoint stage development.

Nếu chưa có last.pt hoặc output chưa được lưu, không thể hứa khôi phục lượt chạy đã mất. Xem pipeline_progress.json và log trước khi chọn stage. Nếu thư mục working đã có run mới hơn, notebook từ chối ghi đè bằng checkpoint Input cũ.

## 8. Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Chạy xong rất nhanh, không có trọng số | Kiểm MODE; 00 mặc định check, không train |
| Kernel source must be less than 1 megabytes | Import lại file mới dưới 900 KB; thay source cũ, không nối thêm toàn bộ source vào notebook đang có. Xóa output cũ trước khi import/lưu |
| Bật GPU nhưng vẫn lỗi thiếu GPU | Kiểm quota/session; không đặt REQUIRE_GPU=False để train nhầm CPU |
| Không tìm thấy HMS / nhiều train.csv | Đặt DATA_ROOT theo Input thực có train.csv và train_spectrograms |
| Full run không tìm thấy | Gắn đúng output đã hoàn thành; FULL_RUN_DIRS trỏ thư mục có final.pt, không phải file/ZIP |
| Recipe/hash/architecture mismatch | Dùng notebook v7 và đúng môi trường/checkpoint; không sửa config để bỏ qua kiểm tra |
| Checkpoint pretrained cũ không resume được | Giữ USE_PRETRAINED=True đúng recipe cũ và xếp vào ablation; bảng chính mới chạy False từ đầu |
| CUDA out of memory | Restart session, đóng model khác. Nếu phải giảm batch, tạo recipe mới và chạy lại development/full; ghi rõ khác biệt, không resume budget cũ tùy tiện |
| Public submission chỉ một dòng | Bình thường với dữ liệu ví dụ; dùng submit_ready.ipynb cho Kaggle chạy trên test ẩn |
| Không có nút Submit hoặc bị từ chối quyền | Kiểm quyền late submission/tài khoản; notebook không tự cấp quyền |

## 9. Mỗi người bàn giao cho nhóm

Gửi tên/model, URL version train, ZIP output, development best epoch/KL và per-class metrics, URL version submit và điểm Kaggle nếu có. Ghi rõ thay đổi recipe, seed, thư viện và GPU. Người tổng hợp dùng predictions_val.csv và evaluation/ từ development để so sánh cùng validation, giữ điểm Kaggle thành cột riêng. Chốt ensemble bằng development trước khi xem test.

Nếu lỗi, giữ notebook.log, notebook_status.json, environment.json, pipeline_contract.json và run.log/events.jsonl của stage lỗi. last.pt có thể resume từ epoch hoàn chỉnh đã lưu; best.pt/final.pt để suy luận. Không chỉ gửi ảnh loss, vì traceback/version và ID sample giúp tìm đúng nguyên nhân. Khi session bị dừng cưỡng bức, log/checkpoint chỉ giữ được nếu Kaggle đã lưu output.

[Quy trình khoa học v7](COMPETITION_V7.md), [hướng dẫn Tiến](TIEN_KAGGLE_RUNBOOK.md), [nguồn tham khảo](HMS_SOTA_REVIEW_V7.md). Hướng dẫn thao tác tham khảo [Kaggle notebooks](https://www.kaggle.com/docs/notebooks) và [trang cuộc thi](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview). Chưa train model v7 tại máy điều phối; kiểm thử phần mềm không phải kết quả chất lượng của model.
