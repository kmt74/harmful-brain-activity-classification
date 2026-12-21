# Dàn ý thuyết trình HMS theo phase

Bản đề xuất 21/12/2026, chưa có score thí nghiệm mới. Mỗi slide kết quả phải dùng output thật, có experiment_id và tập đánh giá. Tổng khoảng 22 slide; có thể ghép slide để vừa thời lượng.

| Slide | Câu hỏi/mục đích | Nội dung/hình phải có | Nguồn đầu ra |
|---|---|---|---|
| 1 | Nhóm giải quyết bài gì? | Tên bài, thành viên, mục tiêu dự đoán phân bố sáu lớp EEG | Protocol |
| 2 | Vì sao khó? | Inter-rater disagreement, cửa sổ lặp, khác bệnh nhân, artifacts | EDA + tài liệu |
| 3 | Dữ liệu và nhãn là gì? | Số bệnh nhân/EEG/label_id, ví dụ votes → q, đủ sáu lớp | Audit metadata |
| 4 | Tín hiệu trông ra sao? | Waveform + Kaggle spectrogram của vài lớp, time/frequency/unit rõ | EDA |
| 5 | Có leakage không? | Sơ đồ patient split, overlap=0, checksum, phân bố nhãn và giới hạn | Frozen manifests |
| 6 | Toàn bộ hướng giải pháp? | Sơ đồ phase 0–8, nhánh raw/spec/FM, six probabilities | Roadmap |
| 7 | Xử lý dữ liệu thế nào? | Offset, montage/filter, NaN, raw → STFT/CWT; ví dụ trước/sau | Feature audit |
| 8 | Học nhãn mềm bằng gì? | KL, hybrid, gate, Soft CE equivalence; val metric riêng | Loss config |
| 9 | Năm backbone trả lời gì? | Bảng A random initialization, cùng recipe/budget | B01–B05 development |
| 10 | Loss/augmentation có ích không? | Bảng ablation one-factor, ΔKL, cùng split/seed | L/R ablations |
| 11 | Biểu diễn có quan trọng không? | Kaggle spec vs EEG-STFT vs CWT trên cùng backbone | R04/R05 |
| 12 | Model raw EEG hoạt động thế nào? | Sơ đồ CNN–Squeezeformer và input shape/downsampling | T02 |
| 13 | EEG-to-image là gì? | Sơ đồ embedding waveform → B3, khác spectrogram B3 ở đâu | T03 |
| 14 | Foundation model có thực sự hơn? | CBraMod/REVE probe vs FT, nguồn pretrained, chi phí | F01–F04 |
| 15 | Fusion thêm gì? | Raw-only/spec-only/concat/attention/contrastive/Mamba | M01–M04 |
| 16 | Bảng thực nghiệm giống mẫu | Bảng B + ablation với input, pretraining, loss, split, KL/F1/cost | Confirmation outputs |
| 17 | Kết quả ổn định không? | Outer folds, seed mean/SD, patient bootstrap paired ΔKL | CV + uncertainty |
| 18 | Model nhầm những lớp nào? | Confusion matrix + per-class recall/F1, lỗi low/high votes | OOF predictions |
| 19 | Xác suất có đáng tin không? | Soft-target Brier/reliability, ca q chia phiếu, confidence | Calibration report |
| 20 | Model nhìn đâu và khi nào lỗi? | Waveform/spec/occlusion/Grad-CAM + đúng/sai, có giới hạn giải thích | Interpretation |
| 21 | Kết quả cuối đánh giá ở đâu? | CV rõ protocol, Kaggle score thực trả riêng cột, params/latency/VRAM | Final summary |
| 22 | Kết luận nào được dữ liệu hỗ trợ? | Câu trả lời 5 research questions, kết quả âm, giới hạn và hướng tiếp | Bằng chứng toàn bộ |

Bảng kết quả đề nghị:

| ID | Input | Model | Pretrain | Loss | Tập đánh giá | N patient/row | KL ↓ | Macro-F1 ↑ | Recall SZ ↑ | VRAM | Thời gian |
|---|---|---|---|---|---|---|---|---|---|---|
| Chưa chạy | — | — | — | — | — | — | — | — | — | — | — |

Bảng ablation đề nghị:

| Mốc | Thay đúng một thành phần | Cùng split/seed? | ΔKL so mốc | CI paired theo bệnh nhân | Chi phí đổi |
|---|---|---|---|---|---|
| Chưa chạy | — | — | — | — | — |

Không điền điểm từ paper vào bảng của nhóm. Điểm confirmation CV, development dùng chọn recipe và score Kaggle là ba thứ khác nhau. Không đo val cũ của model full-data rồi gọi là held-out. Không dùng t-SNE/heatmap để thay bằng chứng định lượng.
