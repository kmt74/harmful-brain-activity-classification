# Kiểm chứng phân phối train/validation/test HMS — 03/12/2026

Kết quả được tính từ dữ liệu HMS cục bộ đã tải. Đây là kiểm chứng chia tập và thí nghiệm chẩn đoán có giới hạn, không phải kết quả train Small CNN đầy đủ.

## Kết luận và phạm vi xác nhận

Cả ba tập được lấy từ cùng nguồn HMS, tách nguyên bệnh nhân. Cân phân phối được kiểm tra bằng các thống kê hữu hạn; không thể chứng minh toàn bộ phân phối chung P(X,Y) giống hệt nhau, hoặc bảo đảm validation loss giảm.

V4 cân histogram lớp toàn cục nhưng còn lệch số đoạn/bệnh nhân và chất lượng nhãn trong từng lớp. V5 bổ sung những ràng buộc đó trước khi đọc kết quả của các mô hình chẩn đoán; không chọn split theo điểm model trên test.

| version | split | rows | patients | agreement | entropy | high_votes_fraction | median_segments_per_patient | q90_segments_per_patient | max_segments_per_patient |
|---|---|---|---|---|---|---|---|---|---|
| v3 | test | 10718 | 195 | 0.7754 | 0.4644 | 0.4198 | 17.0000 | 96.4000 | 2185 |
| v3 | train | 85405 | 1561 | 0.8245 | 0.3749 | 0.3667 | 19.0000 | 121.0000 | 1403 |
| v3 | val | 10677 | 194 | 0.7885 | 0.4309 | 0.3867 | 20.0000 | 106.9000 | 2215 |
| v4 | test | 10680 | 195 | 0.8144 | 0.3789 | 0.3607 | 7.0000 | 151.2000 | 685 |
| v4 | train | 85440 | 1560 | 0.8166 | 0.3894 | 0.3745 | 21.0000 | 111.1000 | 2215 |
| v4 | val | 10680 | 195 | 0.8131 | 0.4005 | 0.3839 | 8.0000 | 138.2000 | 942 |
| v5 | test | 10657 | 195 | 0.8114 | 0.4040 | 0.3766 | 24.0000 | 138.6000 | 798 |
| v5 | train | 85410 | 1560 | 0.8172 | 0.3870 | 0.3742 | 19.0000 | 112.0000 | 2215 |
| v5 | val | 10733 | 195 | 0.8112 | 0.3947 | 0.3704 | 22.0000 | 152.6000 | 685 |

## Phân phối nhãn và số phiếu theo lớp

| version | split | high_votes_fraction | patients | effective_patients |
|---|---|---|---|---|
| v3 | test | 0.5254 | 28 | 8.4988 |
| v3 | train | 0.4954 | 203 | 28.7277 |
| v3 | val | 0.5189 | 20 | 1.1418 |
| v4 | test | 0.5461 | 21 | 6.9154 |
| v4 | train | 0.4669 | 209 | 21.4001 |
| v4 | val | 0.7119 | 21 | 5.8891 |
| v5 | test | 0.5206 | 35 | 11.0553 |
| v5 | train | 0.4966 | 185 | 20.7588 |
| v5 | val | 0.5150 | 31 | 13.8222 |

Xem class_annotation_coverage.csv cho toàn bộ sáu lớp. 'Effective patients' = (sum n_i)^2/sum n_i^2 là chỉ số tập trung trọng số đoạn, không phải xác nhận các đoạn độc lập.

## Các tiêu chí đã đo giữa từng cặp tập

Các ngưỡng là lựa chọn thiết kế của nhóm, không phải chuẩn phổ quát. Không dùng p-value lớn để tuyên bố cùng phân phối; các cửa sổ trong cùng bệnh nhân có tương quan.

| version | max_class_pair_gap_pp | max_high_votes_pair_gap_pp | min_holdout_effective_patients | max_holdout_patient_class_share |
|---|---|---|---|---|
| v3 | 3.4758 | 29.1033 | 1.0202 | 0.9900 |
| v4 | 0.8895 | 24.5003 | 5.0425 | 0.3239 |
| v5 | 0.6306 | 3.3130 | 11.0553 | 0.2064 |

Ràng buộc v5: mỗi holdout 10% bệnh nhân; số đoạn mục tiêu 10% cho phép ±0,5% tương đối (tức khoảng 9,95–10,05% dữ liệu); marginal hard/soft/strata nằm trong ±2% tương đối quanh lượng mục tiêu; nhóm số đoạn/bệnh nhân cân theo strata; high-vote và ba strata đồng thuận trong từng lớp ±2 điểm phần trăm so với toàn lớp; soft-target conditional trong mỗi lớp ±2,5 điểm phần trăm; agreement toàn cục ±0,5 điểm phần trăm; N hiệu dụng từng lớp holdout ≥10 trên HMS. Vì vậy các cặp holdout có trần thiết kế lần lượt 4 và 5 điểm phần trăm cho annotation/conditional-soft. Training optimizer, input preprocessing và loss không đổi.

Bệnh nhân quá lớn để thỏa trần trọng số lớp được giữ ở train. Phương án này là holdout phân tầng có chủ đích, chưa đại diện đầy đủ mọi độ dài bản ghi cực lớn. Cần báo giới hạn và dùng nhiều fold theo bệnh nhân trong pool phát triển khi có GPU.

## Kiểm tra tín hiệu trên toàn bộ cửa sổ

Đã đọc 106,800 cửa sổ từ 11,138 file, trích 48 đặc trưng mô tả từ preprocessing chung; thời gian 1005.0 giây. Bao gồm log-amplitude thô, tỷ lệ thiếu, thay đổi theo thời gian và mean/std bốn dải tần cho từng vùng. Không thay input của model. Đặc trưng chi tiết theo ID ở runs/ bị Git bỏ qua.

So sánh mô tả cả theo đoạn và theo trung vị từng bệnh nhân, toàn tập và trong từng lớp. KS là khoảng cách ECDF; SMD là độ lệch trung bình chia pooled SD. Không báo IID p-value theo đoạn. Mức |SMD|>0,2 được gắn cờ mô tả, không phải phép kiểm định tương đương hay điều kiện để đổi lại split sau khi nhìn điểm test.

| version | max_patient_signal_ks | median_abs_smd | max_abs_smd | comparisons_above_smd_02 |
|---|---|---|---|---|
| v3 | 0.7500 | 0.1307 | 1.1104 | 323 |
| v4 | 0.4762 | 0.1161 | 0.7634 | 284 |
| v5 | 0.4612 | 0.1011 | 0.7155 | 231 |

Những khác biệt lớn nhất của bản hiện hành:

| class | comparison | feature | n_train | n_holdout | ks_distance | standardized_mean_difference |
|---|---|---|---|---|---|---|
| GPD | val_vs_test | RL_beta_low_std | 28 | 23 | 0.3339 | -0.7155 |
| LRDA | val_vs_test | RP_delta_mean | 40 | 38 | 0.3316 | -0.6438 |
| LRDA | val_vs_test | RP_theta_std | 40 | 38 | 0.3039 | 0.6335 |
| GPD | val_vs_test | RL_theta_std | 28 | 23 | 0.3339 | -0.5885 |
| GPD | val_vs_test | RP_theta_std | 28 | 23 | 0.4130 | -0.5724 |
| LRDA | val_vs_test | RL_delta_mean | 40 | 38 | 0.2447 | -0.5430 |
| GPD | train_vs_test | RL_beta_low_mean | 174 | 23 | 0.2521 | -0.5425 |
| GPD | val_vs_test | RL_beta_low_mean | 28 | 23 | 0.3416 | -0.5321 |
| LRDA | val_vs_test | RP_alpha_std | 40 | 38 | 0.2763 | 0.5138 |
| GPD | train_vs_test | RP_beta_low_mean | 174 | 23 | 0.3048 | -0.4903 |
| GPD | val_vs_test | RP_beta_low_std | 28 | 23 | 0.3866 | -0.4841 |
| GPD | train_vs_test | RL_beta_low_std | 174 | 23 | 0.2681 | -0.4832 |

Các giá trị lớn trong bảng là giới hạn còn tồn tại, không được bỏ qua để ghi 'cùng phân phối hoàn toàn'. Kiểm tra các đặc trưng mô tả không loại trừ domain shift ở thông tin chưa đo hoặc thay đổi bệnh viện/thiết bị không có metadata.

Để tránh coi mọi chênh lệch trong nhóm bệnh nhân nhỏ là lỗi split, đã chạy 300 phép gán ngẫu nhiên nguyên bệnh nhân, giữ số bệnh nhân mỗi phần, làm tham chiếu cho biến thiên lấy mẫu. Đây không phải p-value hoặc phép kiểm định tương đương vì split thực tế được chọn có ràng buộc:

| version | actual_max_abs_SMD | random_reference_max_SMD_q025 | random_reference_max_SMD_median | random_reference_max_SMD_q975 |
|---|---|---|---|---|
| v3 | 1.1104 | 0.5224 | 0.7469 | 1.0699 |
| v4 | 0.7634 | 0.5275 | 0.7576 | 1.1044 |
| v5 | 0.7155 | 0.5156 | 0.7481 | 1.0947 |

## Kiểm tra trùng nội dung cửa sổ

| version | hash | duplicate_hash_groups | cross_patient_groups | cross_split_groups | cross_split_rows | cross_split_different_consensus_groups |
|---|---|---|---|---|---|---|
| v3 | raw_sha256 | 0 | 0 | 0 | 0 | 0 |
| v3 | normalized_sha256 | 0 | 0 | 0 | 0 | 0 |
| v4 | raw_sha256 | 0 | 0 | 0 | 0 | 0 |
| v4 | normalized_sha256 | 0 | 0 | 0 | 0 | 0 |
| v5 | raw_sha256 | 0 | 0 | 0 | 0 | 0 |
| v5 | normalized_sha256 | 0 | 0 | 0 | 0 | 0 |

Hash chuẩn hóa kiểm tra exact float32 model input; hash raw đưa NaN/Inf/giá trị âm về sentinel -1 vì tất cả bị mask trong preprocessing. Phát hiện trùng chính xác không tương đương loại trừ mọi bản sao gần giống hoặc mọi lỗi ID bệnh nhân.

## Thí nghiệm train/validation — không chấm model trên test

Đầu phân biệt miền có một quan sát/ bệnh nhân (trung vị đặc trưng), 5-fold out-of-fold; chỉ dùng train và validation. AUC gần 0,5 không chứng minh phân phối bằng nhau; AUC cao là bằng chứng đặc trưng đã đo phân biệt được hai nhóm. CI resample bệnh nhân từ dự đoán OOF cố định, không refit từng bootstrap.

| version | head | patient_OOF_AUC | CI_low | CI_high |
|---|---|---|---|---|
| v3 | linear | 0.5048 | 0.4603 | 0.5490 |
| v3 | nonlinear | 0.5244 | 0.4811 | 0.5682 |
| v4 | linear | 0.4778 | 0.4350 | 0.5209 |
| v4 | nonlinear | 0.4641 | 0.4252 | 0.5047 |
| v5 | linear | 0.4624 | 0.4205 | 0.5068 |
| v5 | nonlinear | 0.4937 | 0.4486 | 0.5350 |

Probe học nhãn: chuẩn hóa đặc trưng bằng train, Ridge cố định alpha=10 dự đoán sáu soft targets rồi clip/chuẩn hóa; so prior phân bố train trên validation. Một cấu hình, không tuning và không thay backbone chính. CI bootstrap chênh KL theo bệnh nhân.

| version | prior_val_KL | probe_val_KL | probe_minus_prior | CI_low | CI_high |
|---|---|---|---|---|---|
| v3 | 1.3382 | 1.4252 | 0.0870 | -0.2392 | 0.3849 |
| v4 | 1.3667 | 1.2804 | -0.0863 | -0.2603 | 0.1368 |
| v5 | 1.3734 | 1.3149 | -0.0584 | -0.2104 | 0.1037 |

Ridge không tối ưu trực tiếp KL và cần clip xác suất; nó có thể không hơn prior. Đã báo riêng thêm một đầu softmax tuyến tính với soft-label CE/KL + L2=0,001, tối đa 150 vòng L-BFGS, cùng cấu hình cho mọi split, không tuning. Cả hai đầu đều được báo, không chọn/bỏ đầu theo điểm đẹp:

| version | softmax_val_KL | softmax_minus_prior | CI_low | CI_high | optimizer_converged |
|---|---|---|---|---|---|
| v3 | 1.2200 | -0.1182 | -0.3140 | 0.0269 | True |
| v4 | 1.2151 | -0.1516 | -0.3035 | 0.0245 | False |
| v5 | 1.2009 | -0.1725 | -0.2911 | -0.0566 | False |

Probe chỉ kiểm tra tín hiệu học được bằng các đầu đơn giản trong ngân sách đã khai báo. Không chứng minh CNN sẽ đạt cùng mức KL, không dùng để chọn lại test và không đưa vào bảng backbone chính của nhóm.

## Tái lập và sử dụng

1. Giữ nguyên mapping/checksum đã phát hành, cả năm dùng cùng bản. Các notebook cũ được giữ trong notebooks/archive/.
2. Phiên bản split mới cần train lại từ đầu: checkpoint cũ có thể đã thấy bệnh nhân thuộc test mới.
3. Validation chọn checkpoint. Test nội bộ chỉ đánh giá sau khi khóa cả năm cấu hình, báo KL theo đoạn và phân tích theo bệnh nhân; không chọn split/seed theo điểm đẹp.
4. Kaggle là đánh giá bổ sung trên test ẩn; không cần lấy nhãn ẩn để làm phân tích nội bộ.

```powershell
python scripts/extract_split_diagnostics.py --data-root D:/Datasets/hms-harmful-brain-activity-classification --output runs/new_split_audit --workers 4
python scripts/validate_split_distribution.py --data-root D:/Datasets/hms-harmful-brain-activity-classification --cache runs/new_split_audit --output reports/new_split_audit
python scripts/write_split_validation_report.py --reports reports/new_split_audit
```

Các bảng tổng hợp không chứa EEG thô hoặc dự đoán test của model. Hình [split_comparison.png](split_comparison.png) đối chiếu nhãn, high-vote conditional và số đoạn/bệnh nhân.

Phương pháp tham khảo: [scikit-learn — grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [SciPy — KS statistic và giả định mẫu độc lập](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html).
