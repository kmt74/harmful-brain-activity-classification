# Đợt 2: bắt đầu từ đây

[Kế hoạch và hướng dẫn chạy đầy đủ](../docs/PHASE2_EXECUTION_PLAN.md). Một loss KL cho cả đợt 2; chung mapping bệnh nhân, nhãn và metric, riêng adapter đầu vào. Không ghi đè notebook đợt 1.

- `00_shared_hms_phase2.ipynb`: check/template.
- `07_tien_b3_kl_control.ipynb`: B3 input cũ, KL.
- `08_manh_eeg_to_image_b3.ipynb`: EEG-to-image adaptation.
- `09_thao_cwt_b3.ipynb`: Morlet CWT + B3.
- `10_nhuong_cnn_squeezeformer.ipynb`: raw sequence adaptation.
- `11_kien_compare_ensemble.ipynb`: so dev hoặc OOF hoàn chỉnh và equal ensemble; đặt RUN_DIRS/OOF_RUN_DIRS.
- `12_kien_nested_patient_cv.ipynb`: recipe đã khóa, inner chọn epoch và outer đánh giá; có restore từng fold.
- `13_shared_eda_quality.ipynb`: EDA toàn metadata, scan raw quality tùy chọn, không train mạng.

Đầu tiên MODE=check, sau đó develop. Chỉ model chốt mới all/full_train. Mỗi notebook có evaluation cuối, log/checkpoint; full fit sinh submit_ready.ipynb offline. Không dùng điểm full-fit trên val cũ như kết quả ngoài mẫu.

---

# Notebook HMS hiện hành — v7

**Bản dễ đọc 07/12/2026:** mỗi file **62 cell / khoảng 344 KB**, code không bị giấu trong runtime nén. Luồng v7, cấu hình và checksum mapping đầy đủ giữ nguyên. Tất cả mặc định USE_PRETRAINED=False để chỉ khác backbone. Đối chiếu pipeline_contract.json; giữ notebook.log/environment.json/notebook_status.json và log/checkpoint từng stage khi debug. Tải lại bộ file mới để có các cell chi tiết.

Mỗi notebook độc lập với repo, có sẵn mapping bệnh nhân, tiền xử lý, hybrid loss, model, checkpoint, log và đánh giá ở cell cuối. [Giao thức đầy đủ](../docs/COMPETITION_V7.md), [cách chạy trên Kaggle](../docs/KAGGLE_SETUP.md), [nguồn tham khảo](../docs/HMS_SOTA_REVIEW_V7.md).

| Notebook | Thành viên | Model |
|---|---|---|
| [00_shared_hms_pipeline.ipynb](00_shared_hms_pipeline.ipynb) | Mẫu chung | Chọn MODEL_NAME; mặc định check |
| [01_tien_small_cnn.ipynb](01_tien_small_cnn.ipynb) | Tiến | Small CNN |
| [02_nhuong_resnet18.ipynb](02_nhuong_resnet18.ipynb) | Nhương | ResNet-18 |
| [03_thao_efficientnet_b0.ipynb](03_thao_efficientnet_b0.ipynb) | Thảo | EfficientNet-B0 |
| [04_manh_efficientnetv2_b3.ipynb](04_manh_efficientnetv2_b3.ipynb) | Mạnh | EfficientNetV2-B3 |
| [05_kien_convnext_tiny.ipynb](05_kien_convnext_tiny.ipynb) | Kiên | ConvNeXt-Tiny |
| [06_tien_efficientnet_b2.ipynb](06_tien_efficientnet_b2.ipynb) | Tiến — thử thêm | EfficientNet-B2 |

**Cách tiện nhất: MODE='all'**, mặc định trong notebook thành viên. Chỉ cần một lần Save Version / Run All cho hai giai đoạn train và public preview. Output có **submit_ready.ipynb** để import thành notebook nộp riêng: gắn output train + HMS, tắt Internet và giữ MODE='submit'. Phiên nộp chỉ suy luận. Cần đủ thời gian/quota cho hai lượt train khi chạy all.

Nếu cần chia phiên để vừa quota, vẫn có thể chạy theo thứ tự:

1. MODE='develop': 96.067 dòng train / 10.733 validation, không trùng bệnh nhân; chọn best_epoch theo KL, early stopping patience 4.
2. MODE='full_train': Add Input output develop; khởi tạo model mới và học **đủ 106.800 dòng có nhãn**, số epoch lấy từ development.
3. MODE='submit': Add Input output full_train; Internet OFF; chỉ suy luận, xuất /kaggle/working/submission.csv theo test.csv mà Kaggle cung cấp lúc chấm.

MODE='check' chỉ đọc dữ liệu, không tạo model. Không còn test nội bộ trong v7; điểm validation thuộc model development, không phải model đã học toàn bộ. Test công khai một dòng là ví dụ, không có nhãn test ẩn để xuất accuracy/F1.

Đã kiểm tra dữ liệu và phần mềm tại máy điều phối; chưa train model v7. Giữ ZIP output của từng phiên, config/history, predictions_val.csv, đánh giá, best.pt/last.pt/final.pt và SHA256 để tổng hợp. Không commit dữ liệu thô hoặc trọng số lên GitHub.

Các notebook v3–v6 được giữ trong [archive](archive/README.md), chỉ dùng cho run cũ tương ứng. [02_tien_kaggle_inference.ipynb](02_tien_kaggle_inference.ipynb) thuộc luồng cũ bốn kênh; model v7 dùng MODE='submit' ngay trong notebook thành viên. Link cũ 03_tien_efficientnet_b2.ipynb chứa cùng nội dung với bản 06 v7.
