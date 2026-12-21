# Đợt 2 HMS: kế hoạch chạy, notebook và cách viết báo cáo

Đây là kế hoạch triển khai sau khi nhóm đã chạy xong năm baseline. **Chốt một loss: KL trên nhãn mềm sáu lớp.** Không sửa kết quả/notebook đợt 1 và không hứa ứng viên mới sẽ thắng. Các notebook mới là triển khai lấy ý tưởng, chưa có điểm model mới cho đến khi nhóm chạy trên Kaggle.

## 1. Vì sao 50 giây, không phải tùy chọn ngẫu nhiên?

Trong HMS, chuyên gia xem **50 giây EEG**, nhưng biểu quyết sự kiện ở **10 giây trung tâm**. Ở 200 Hz, 50 giây có 10.000 điểm/kênh. Chuyên gia còn được xem phổ ngữ cảnh khoảng 5 phút trước/sau. Đây là lý do ta dùng cửa sổ EEG 50 giây và Kaggle spectrogram 600 giây; không có nghĩa trạng thái không đổi suốt 50 giây. [VIPEEGNet, phần dữ liệu và kiến trúc](https://www.nature.com/articles/s41746-025-02154-4), [dữ liệu HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data).

Nếu `eeg_label_offset_seconds = 35`, lấy `[7000:17000)` từ recording 200 Hz. Nhãn thuộc giây 55–65 của recording, tức giây 20–30 của cửa sổ. Không cắt giữa cả file train khi metadata cho một offset khác. Một file có thể chứa nhiều cửa sổ/nhãn, chồng lấn và thậm chí chuyển trạng thái.

**Inference:** có offset thì dùng offset; test không có offset thì lấy 50 giây giữa recording được Kaggle cung cấp (file ví dụ dài đúng 50 giây thì start=0). Thiếu chiều dài hoặc offset sai phải báo lỗi có EEG ID, không âm thầm lấy cửa sổ khác.

50 giây là mốc theo quy trình gán nhãn, **chưa phải bằng chứng tối ưu độ dài**. Thử 10 giây trung tâm so với 50 giây là ablation có giá trị, nhưng không cần thêm trong vòng chạy bắt buộc hiện tại. Không tự gán cùng nhãn cho crop dịch xa vùng trung tâm. Zero-phase filtering dùng cả ngữ cảnh là hợp lệ cho bài offline; không gọi hệ thống này là dự đoán thời gian thực có tính nhân quả.

## 2. Phạm vi chốt và câu hỏi nghiên cứu

1. Biểu diễn phổ dựng sẵn so với EEG raw/CWT/biến đổi học được khác nhau ra sao trên bệnh nhân chưa dùng để fit?
2. Một mô hình chuỗi nhỏ có bổ sung thông tin cho CNN ảnh không?
3. Trung bình xác suất của các nhánh có cải thiện so với model đơn và có đáng chi phí?

Không chạy đồng thời hàng chục loss/model trong ma trận khảo sát cũ. Foundation model, Mamba, contrastive, distillation và curriculum high-vote được giữ làm hướng mở rộng sau khi hoàn thành các mốc dưới đây. Không thêm auxiliary loss vào đợt này.

## 3. Bộ notebook và phân công

| File trong notebooks/ | Người | Việc thực hiện | Mặc định |
|---|---|---|---|
| 00_shared_hms_phase2.ipynb | Cả nhóm | Template/check dữ liệu, đổi EXPERIMENT khi cần | check |
| 07_tien_b3_kl_control.ipynb | Tiến | B3 input cũ, chỉ đổi hybrid → KL | develop |
| 08_manh_eeg_to_image_b3.ipynb | Mạnh | Learned EEG-to-image + B3 ImageNet | develop |
| 09_thao_cwt_b3.ipynb | Thảo | CWT Morlet + B3 random | develop |
| 10_nhuong_cnn_squeezeformer.ipynb | Nhương | CNN + attention/convolution chuỗi | develop |
| 11_kien_compare_ensemble.ipynb | Kiên | So kết quả dev/OOF, subgroup, paired CI, equal ensemble | compare |
| 12_kien_nested_patient_cv.ipynb | Kiên + chủ model | Xác nhận các recipe đã khóa, cùng outer/inner mapping | cv |
| 13_shared_eda_quality.ipynb | Tiến + cả nhóm | Hình/bảng EDA, inventory, overlap; raw quality tùy chọn | eda |

Phân công năm baseline cũ không thay đổi. Notebook 06 EfficientNet-B2 vẫn là thử thêm, không bắt buộc chạy lại. Mọi notebook mới hiện code theo từng cell và có đánh giá cuối notebook.

## 4. Dùng chung cái gì, phần nào riêng?

### Chung về bài toán và đánh giá

- Cùng label_id, patient_id, sáu vote, thứ tự lớp; q = votes/sum(votes).
- Cùng development v7: 96.067 dòng/1.755 bệnh nhân train và 10.733 dòng/195 bệnh nhân val; checksum CSV `097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c`.
- Cùng KL(q || softmax(logits)), `batchmean`, không trọng số lớp/phiếu, không nén q thành consensus để train. Soft CE cùng gradient nên không train thêm một bộ riêng. Hard CE/Focal không được dùng.
- Cùng AdamW, weight decay .01, cosine min LR 1e-6, tối đa 15 epoch, patience 4, chọn checkpoint theo KL toàn validation. Full fit có số epoch cố định từ development và không có validation.
- Cùng log, checkpoint, quy tắc resume/reload, coverage sample, metric và kiểm submission.
- Không bỏ mẫu đánh giá ít phiếu hoặc thiếu tín hiệu để làm đẹp score. Đánh giá đủ mọi dòng, có subgroup riêng.

### Riêng ở đầu vào và kiến trúc

| Nhánh | Đọc/xử lý | Input model | Khởi tạo / LR / batch |
|---|---|---|---|
| B3-KL control | Kaggle spec theo offset, 600 giây + trung tâm khoảng 50 giây; log1p/q995/z-score từng cửa sổ | 8×100×300 | random / 3e-4 / 16 |
| EEG-to-image | Raw 50 giây → 16 kênh bipolar → lọc → clip/scale → projection học được → ảnh | 16×10000; ảnh 3×160×512 bên trong model | B3 ImageNet / 1e-4 / 8 |
| CWT-B3 | Cùng raw tiền xử lý → downsample 100 Hz → Morlet power → average 4 nhóm → log/clip/z-score | 4×64×300 | random / 3e-4 / 16 |
| CNN–Squeezeformer | Cùng raw tiền xử lý → waveform/128µV → CNN downsample → 157 temporal tokens | 16×10000 | random / 3e-4 / 16 |

Raw dùng các chuỗi LL/RL/LP/RP (mỗi chuỗi 4 cặp), loại EKG, lọc Butterworth bậc 3, 0,5–45 Hz dạng SOS zero-phase, clip ±1024 µV. NaN/Inf được nội suy **trong cửa sổ**, electrode rỗng hoàn toàn dùng 0 và ghi audit. Không fit scaler trên train+val. Không gắn log1p cho waveform âm. Nhánh raw chỉ scale biên độ nhẹ trong train; CWT và Kaggle spec mask time/frequency trong train. Val/test không augment.

CWT triển khai Morlet w0=6, 64 tần số logspace0,5–40Hz, reflection 9 giây, 4 nhóm power, area pooling 300 bins. **Đây là recipe của nhóm, không chép nguyên hệ thống Sony.** CWT có edge effect, downsampling, pooling và mất pha; cần ghi các hạn chế đó.

EEG-to-image là **VIPEEGNet-inspired**: signed Conv1d projection, chuẩn hóa theo ảnh, canvas 160×512 và central feature pooling; không giống hệt positive-weight projection/pixel scaling/canvas của paper. CNN–Squeezeformer cũng là bản compact lấy ý tưởng attention+convolution, không phải tái lập đầy đủ code hạng 3. Không dùng điểm paper làm kết quả của nhóm. [VIPEEGNet](https://www.nature.com/articles/s41746-025-02154-4), [Sony](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/discussion/492560), [hạng 3](https://github.com/darraghdog/kaggle-hms-3rd-place-solution).

**Công bằng:** đây là so sánh hệ thống, không còn chỉ khác backbone. Input, pretraining, LR, batch, augmentation phải hiện trong bảng. Lượt B3-KL so với B3-hybrid đợt1 chỉ diễn giải tác động loss nếu các cấu hình còn lại thực sự giống. So CWT với Kaggle spec cho thấy khác biệt cả ngữ cảnh và biểu diễn, không chứng minh riêng biến đổi CWT thắng STFT; muốn chứng minh cần cùng raw window/STFT/backbone trong một ablation bổ sung.

## 5. Các phase thực hiện và điều kiện chuyển bước

### A — Thu hồi baseline và kiểm dữ liệu (Tiến/ Kiên)

- Thu best development predictions/config/history/log/weights từ năm người. Kết quả final/full-data không thay được development predictions.
- Dùng notebook11 với RUN_DIRS để kiểm cùng split/ID và xuất bảng cũ; giữ ghi nhãn loss hybrid nếu thực tế chạy hybrid.
- Chạy MODE=check ở 07–10. Preflight kiểm tồn tại mọi file ID và đọc12 mẫu phủ train/val×6lớp, vẽ đầu vào. Đây không phải scan chất lượng toàn bộ106.800 cửa sổ.
- Gate: đúng shape/offset, hữu hạn, target đúng, không giao patient/EEG/spec, biết chi phí CWT, dependency phù hợp Kaggle GPU.
- Notebook 13 xuất hình/bảng EDA từ toàn metadata. Để scan chất lượng EEG thô, bật SCAN_RAW_QUALITY=True; mặc định chỉ200 cửa sổ được lấy mẫu seed42. Đặt RAW_AUDIT_MAX_WINDOWS=None để scan đủ106.800 cửa sổ, không train model. Phải báo đúng scope lấy mẫu hay toàn bộ.

### B — Sàng lọc bốn cấu hình (mỗi người phụ trách)

- 07 B3-KL là cầu nối loss; có thể bỏ lượt này nếu B3 đợt1 đã là KL với đúng recipe.
- 08/09/10 mỗi cấu hình1 seed 42, cùng holdout. Dùng MODE=develop, chưa full-train cả bốn.
- Trước chạy dài, thực hiện bản pilot riêng `EPOCHS=1`, OUT_DIR khác để bắt OOM/đo thời gian. Pilot không dùng làm số liệu so15epoch, không resume sang budget khác. MODE=check không kiểm forward GPU/backbone.
- Nếu OOM, giảm batch trước và ghi override, tên experiment/run khác. Không hứa cùng batch/effective optimization khi thay batch.
- Gate: train hoàn thành hoặc early stop hợp lệ, best.pt reload khớp toàn val, không NaN, có đủ artifact. Không đổi seed/split để tìm score đẹp.

### C — Phân tích dev và khóa hai recipe

- Notebook 11 RUN_DIRS gồm các development folders; mục đầu là reference paired comparison. Cùng IDs mới được so.
- Đọc KL, Macro-F1, subgroup số phiếu/agreement, learning curve, chi phí; không so tổng hybrid train loss trực tiếp với val KL.
- Equal ensemble chỉ trung bình xác suất với trọng số cố định. Chọn ensemble members bằng development phải được ghi là model selection.
- Khóa hai ứng viên và mọi hyperparameter trước CV. Không tune weight/temperature trên toàn OOF rồi báo score là độc lập.

### D — Xác nhận cùng patient CV

- Notebook 12, đặt EXPERIMENT và mọi override đúng recipe đã chốt. Hai ứng viên  × 5 outer folds  × (1 inner-development + 1 fresh-outer-fit) = **20 lượt fit**, chưa tính pilot. Không phải 10 lượt fit tổng cộng.
- Mapping được đóng băng ở [nested_patient_folds.csv](../artifacts/hms_phase2/nested_patient_folds.csv) và [manifest](../artifacts/hms_phase2/nested_manifest.json); payload nhúng trong notebook. Không phụ thuộc sklearn của từng máy để chia lại.
- Trong mỗi outer-train, inner fold 1 (~10%) chọn best_epoch, còn lại train. Sau đó khởi tạo mới, fit toàn outer-train đúng epoch đã chọn; outer-test chỉ dự đoán sau cùng. Inner 10 folds là lưu phân bổ, không tự chạy 10 vòng inner training/tuning.
- Chạy từng outer fold qua CV_OUTER_FOLDS=[0]…[4] nếu quota ít; gắn output cũ và đặt RESTORE_CV_DIR trước phiên tiếp theo để gom/resume. Muốn chạy các fold song song phải có bước hợp nhất/kiểm provenance riêng; notebook hiện hỗ trợ tuần tự+restore.
- Đủ 5 folds, mỗi label đúng 1 OOF prediction mới có predictions_oof.csv. Partial OOF không phải score toàn bộ.
- Notebook 11 OOF_RUN_DIRS nhận các cross_validation folders hoàn chỉnh, tạo bảng OOF/equal ensemble và paired patient bootstrap.
- **Giới hạn:** shortlist đã chọn từ dev trên cùng cohort nên OOF là kiểm độ ổn định cho shortlist cố định, không phải cohort ngoài hoàn toàn mới. Đánh giá cả thủ tục chọn họ model cần đưa lựa chọn đó vào inner loop; không tuyên bố nested selection hoàn chỉnh cho toàn nghiên cứu này.

### E — Full fit và Kaggle

- Chốt model/ensemble bằng bằng chứng ngoài mẫu, rồi chạy MODE=full_train trên dữ liệu đủ106.800 dòng, dùng epoch đã chọn từ development của cùng recipe. Không warm-start weights development.
- Tham số ở full_train phải giống development (kể cả cache path, AMP, budget/overrides); attach output development và đặt DEVELOPMENT_RUN_DIR rõ ràng.
- Import submit_ready.ipynb được sinh trong output, Add Input output full+HMS, GPU ON, Internet OFF. Đặt FULL_RUN_DIRS nếu auto-detect có nhiều run. Nhiều full folders → equal ensemble, từng model có đúng adapter riêng.
- Không nộp CV outer weights như model train toàn data; loader chặn việc này. Nếu muốn fold ensemble đó là thiết kế khác phải mô tả riêng.
- Kaggle test ví dụ thường 1 dòng không có nhãn. Hidden inference đọc test.csv thực tế; chỉ Kaggle trả score. Quyền Late Submission/score hiển thị phụ thuộc cuộc thi/tài khoản lúc nộp, không cam kết có private score sau đóng cuộc thi.

## 6. Cách chạy Kaggle và khôi phục

1. Mở [HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification), đăng nhập và chấp nhận điều kiện nếu Kaggle yêu cầu. Đây là bước người dùng thực hiện.
2. Import notebook tương ứng, Add Input đúng data official đầy đủ; không chỉ thêm spectrogram cho raw branch. Chọn GPU, kiểm Internet ON cho train nếu cần lấy timm/ImageNet weights.
3. MODE=check để kiểm input trước. Sau đó MODE=develop, Run All/Save Version. Check không dựng backbone/optimizer; pilot và train mới kiểm tương thích model/GPU.
4. Giữ toàn output, log và URL/version Kaggle. Không giữ kết quả chỉ bằng ảnh chụp loss.
5. Phiên mới: gắn output cũ; dùng RESTORE_DEVELOPMENT_RUN_DIR/RESTORE_FULL_RUN_DIR hoặc RESTORE_CV_DIR tùy stage. Resume ở ranh giới epoch; epoch đang dở chạy lại. Không đổi precision/device AMP, epoch budget, recipe hoặc runtime release khi resume.
6. Một phiên development→fresh full có thể dùng MODE=all sau khi đã khóa phương án; không bắt buộc chia 3 phiên train. Phiên submit offline riêng là cách Kaggle thực thi/chấm, không train lại.

Dependencies: scipy/numpy/pandas/pyarrow/sklearn/matplotlib/torch có trong môi trường Kaggle phù hợp; timm>=1.0,<2 dùng cho B3. Notebook train cài timm nếu thiếu; submit không tải mạng, cần timm sẵn hoặc OFFLINE_WHEEL_DIR chứa wheel/dependencies tương thích. Không tự thay torch/torchvision nền khi chưa kiểm tương thích. Ghi version thực tế trong config/environment.

CWT cache mặc định `/kaggle/temp/hms_phase2_cwt_cache`, ngoài output, có thể không tồn tại sau reset. Float16-roundtrip áp cả hit/miss để train/inference giống nhau. Khoảng16,4 GB cho106.800 cửa sổ (chưa overhead), cần kiểm disk. Cache key gồm recipe, EEG file/path/fingerprint và offset; không lưu augmentation hay label. Thiếu 1 GB trống thì tiếp tục tính mà không ghi cache; vì vậy thời gian có thể tăng. Không đưa cache vào ZIP/Saved Output, không cam kết toàn CWT train sẽ vừa quota trước khi đo pilot.

## 7. Artifact bắt buộc và cuối notebook

- `recipe.json`, `pipeline_contract.json`, `runtime_pipeline.py`, split audit và prior baseline.
- `preflight.json`, input_example.png; lỗi kèm label/eeg/offset và traceback.
- `development/config.json`, `history.csv`, `run.log`, events/run_status, best.pt, last.pt.
- `predictions_val.csv`, reload_verification.json; `evaluation/summary.csv`, per_class.csv, confusion/learning_curve, subgroup/per_sample_errors/extended_metrics.
- Full: final.pt, last.pt, full_fit_summary, submit_ready.ipynb. Resume chứa optimizer, scheduler, scaler, RNG; không chỉ có weights.
- CV: mapping+hash, từng fold inner/outer config/log/weights, outer_evidence.json, predictions_outer.csv; đủ 5 folds có predictions_oof.csv, cv_status và evaluation.
- Compare: bảng dev/OOF tách riêng, equal-ensemble predictions và paired patient CI. CI phản ánh resampling bệnh nhân trong evaluation, không đại diện biến thiên seed và không sửa selection bias.
- Submit: submission.csv và manifest, đủ EEG ID hiện tại, thứ tự lớp cố định, mỗi hàng tổng xác suất 1.
- Cuối notebook hiển thị evaluation đúng scope và tạo phase2_outputs.zip (cần đủ disk cho bản sao checkpoint); PACK_OUTPUT=False nếu thiếu disk, vẫn giữ file gốc. Không bịa metric test ẩn.

## 8. Tiêu chí chốt và hướng báo cáo

**Chính:** mean KL ngoài mẫu trên đủ 6 lớp/toàn bộ mẫu. Báo cả patient-mean KL để thấy ảnh hưởng bệnh nhân nhiều cửa sổ. **Phụ:** Macro-F1/precision/recall theo expert_consensus, confusion matrix, soft Brier đối với q, subgroup theo số phiếu/agreement, thời gian/params/VRAM.

Chọn dựa trên KL ngoài mẫu và độ ổn định các fold; paired CI âm ủng hộ cải thiện. CI chứa 0 thì ghi chưa đủ bằng chứng, cân nhắc chi phí/độ đơn giản. Không dùng accuracy cao trên 5 lớp hoặc subset high-vote của paper làm so sánh trực tiếp với đủ 6 lớp/toàn mẫu.

[Khung báo cáo chi tiết và bảng điền kết quả](../reports/phase2_release/REPORT_STRUCTURE_VI.md). Các nguồn hiện đại đã khảo sát thêm trong [roadmap](HMS_RESEARCH_ROADMAP.md) và [danh sách nguồn](../reports/hms_research_survey_20261221/SOURCES.md). Nhóm không cần chạy thêm foundation model để có một báo cáo hoàn chỉnh theo thiết kế này.
