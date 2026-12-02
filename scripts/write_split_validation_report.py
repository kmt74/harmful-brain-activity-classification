"""Render the measured split audit as a Vietnamese research report; no fabricated values."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def table(frame):
    columns=list(frame.columns)
    lines=["| "+" | ".join(columns)+" |","|"+"|".join(["---"]*len(columns))+"|"]
    for row in frame.itertuples(index=False,name=None):
        lines.append("| "+" | ".join(f"{x:.4f}" if isinstance(x,(float,np.floating)) else str(x) for x in row)+" |")
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--reports",type=Path,required=True)
    args=parser.parse_args();root=args.reports
    summary=pd.read_csv(root/"split_summary.csv")
    joint=pd.read_csv(root/"class_annotation_coverage.csv")
    distances=pd.read_csv(root/"distribution_distances.csv")
    domain=json.loads((root/"domain_oof_checks.json").read_text())
    probes=json.loads((root/"validation_learning_probes.json").read_text())
    certificate=json.loads((root/"audit_certificate.json").read_text())
    lines=["# Kiểm chứng phân phối train/validation/test HMS — 03/12/2026","",
        "Kết quả được tính từ dữ liệu HMS cục bộ đã tải. Đây là kiểm chứng chia tập và thí nghiệm chẩn đoán có giới hạn, không phải kết quả train Small CNN đầy đủ.","",
        "## Kết luận và phạm vi xác nhận","",
        "Cả ba tập được lấy từ cùng nguồn HMS, tách nguyên bệnh nhân. Cân phân phối được kiểm tra bằng các thống kê hữu hạn; không thể chứng minh toàn bộ phân phối chung P(X,Y) giống hệt nhau, hoặc bảo đảm validation loss giảm.","",
        "V4 cân histogram lớp toàn cục nhưng còn lệch số đoạn/bệnh nhân và chất lượng nhãn trong từng lớp. V5 bổ sung những ràng buộc đó trước khi đọc kết quả của các mô hình chẩn đoán; không chọn split theo điểm model trên test.","",
        table(summary),"","## Phân phối nhãn và số phiếu theo lớp","",
        table(joint[joint["class"].eq("LPD")][["version","split","high_votes_fraction","patients","effective_patients"]]),"",
        "Xem class_annotation_coverage.csv cho toàn bộ sáu lớp. 'Effective patients' = (sum n_i)^2/sum n_i^2 là chỉ số tập trung trọng số đoạn, không phải xác nhận các đoạn độc lập.","",
        "## Các tiêu chí đã đo giữa từng cặp tập","",
        "Các ngưỡng là lựa chọn thiết kế của nhóm, không phải chuẩn phổ quát. Không dùng p-value lớn để tuyên bố cùng phân phối; các cửa sổ trong cùng bệnh nhân có tương quan.",""]
    criteria=[]
    for version in joint.version.unique():
        j=joint[joint.version.eq(version)]
        hard=float(j.groupby("class").fraction.agg(lambda x:x.max()-x.min()).max()*100)
        high=float(j.groupby("class").high_votes_fraction.agg(lambda x:x.max()-x.min()).max()*100)
        coverage=pd.read_csv(root/f"{version}_patient_coverage.csv")
        hold=coverage[coverage.split.ne("train")]
        criteria.append({"version":version,"max_class_pair_gap_pp":hard,"max_high_votes_pair_gap_pp":high,
            "min_holdout_effective_patients":hold.effective_patients_by_segment_weight.min(),
            "max_holdout_patient_class_share":hold.largest_patient_share.max()})
    lines.extend([table(pd.DataFrame(criteria)),"",
        "Ràng buộc v5: mỗi holdout 10% bệnh nhân; số đoạn mục tiêu 10% cho phép ±0,5% tương đối (tức khoảng 9,95–10,05% dữ liệu); marginal hard/soft/strata nằm trong ±2% tương đối quanh lượng mục tiêu; nhóm số đoạn/bệnh nhân cân theo strata; high-vote và ba strata đồng thuận trong từng lớp ±2 điểm phần trăm so với toàn lớp; soft-target conditional trong mỗi lớp ±2,5 điểm phần trăm; agreement toàn cục ±0,5 điểm phần trăm; N hiệu dụng từng lớp holdout ≥10 trên HMS. Vì vậy các cặp holdout có trần thiết kế lần lượt 4 và 5 điểm phần trăm cho annotation/conditional-soft. Training optimizer, input preprocessing và loss không đổi.","",
        "Bệnh nhân quá lớn để thỏa trần trọng số lớp được giữ ở train. Phương án này là holdout phân tầng có chủ đích, chưa đại diện đầy đủ mọi độ dài bản ghi cực lớn. Cần báo giới hạn và dùng nhiều fold theo bệnh nhân trong pool phát triển khi có GPU.",""])
    if certificate["signal_audited"]:
        status=json.loads((root/"signal_extraction_status.json").read_text())
        lines.extend(["## Kiểm tra tín hiệu trên toàn bộ cửa sổ","",
            f"Đã đọc {status['rows']:,} cửa sổ từ {status['files']:,} file, trích {status['feature_dimensions']} đặc trưng mô tả từ preprocessing chung; thời gian {status['seconds']:.1f} giây. Bao gồm log-amplitude thô, tỷ lệ thiếu, thay đổi theo thời gian và mean/std bốn dải tần cho từng vùng. Không thay input của model. Đặc trưng chi tiết theo ID ở runs/ bị Git bỏ qua.","",
            "So sánh mô tả cả theo đoạn và theo trung vị từng bệnh nhân, toàn tập và trong từng lớp. KS là khoảng cách ECDF; SMD là độ lệch trung bình chia pooled SD. Không báo IID p-value theo đoạn. Mức |SMD|>0,2 được gắn cờ mô tả, không phải phép kiểm định tương đương hay điều kiện để đổi lại split sau khi nhìn điểm test.",""])
        signal=distances[(distances.scope=="signal")&(distances.unit=="patient_median")]
        ss=signal.assign(abs_smd=signal.standardized_mean_difference.abs()).groupby("version").agg(
            max_patient_signal_ks=("ks_distance","max"),median_abs_smd=("abs_smd","median"),
            max_abs_smd=("abs_smd","max"),comparisons_above_smd_02=("abs_smd",lambda x:int((x>.2).sum())))
        lines.extend([table(ss.reset_index()),"","Những khác biệt lớn nhất của bản hiện hành:",""])
        current="v5" if "v5" in signal.version.unique() else signal.version.iloc[-1]
        top=signal[signal.version.eq(current)].assign(abs_smd=lambda x:x.standardized_mean_difference.abs()).nlargest(12,"abs_smd")
        lines.extend([table(top[["class","comparison","feature","n_train","n_holdout","ks_distance","standardized_mean_difference"]]),"",
            "Các giá trị lớn trong bảng là giới hạn còn tồn tại, không được bỏ qua để ghi 'cùng phân phối hoàn toàn'. Kiểm tra các đặc trưng mô tả không loại trừ domain shift ở thông tin chưa đo hoặc thay đổi bệnh viện/thiết bị không có metadata.","",
            "Để tránh coi mọi chênh lệch trong nhóm bệnh nhân nhỏ là lỗi split, đã chạy 300 phép gán ngẫu nhiên nguyên bệnh nhân, giữ số bệnh nhân mỗi phần, làm tham chiếu cho biến thiên lấy mẫu. Đây không phải p-value hoặc phép kiểm định tương đương vì split thực tế được chọn có ràng buộc:",""])
        references=json.loads((root/"patient_reference_simulations.json").read_text())
        reference_table=[{"version":r["version"],"actual_max_abs_SMD":r["actual_max_abs_patient_signal_smd"],
            "random_reference_max_SMD_q025":r["random_assignment_max_abs_smd_reference_q025_q50_q975"][0],
            "random_reference_max_SMD_median":r["random_assignment_max_abs_smd_reference_q025_q50_q975"][1],
            "random_reference_max_SMD_q975":r["random_assignment_max_abs_smd_reference_q025_q50_q975"][2]} for r in references]
        lines.extend([table(pd.DataFrame(reference_table)),"",
            "## Kiểm tra trùng nội dung cửa sổ","",table(pd.read_csv(root/"exact_window_duplicates.csv")),"",
            "Hash chuẩn hóa kiểm tra exact float32 model input; hash raw đưa NaN/Inf/giá trị âm về sentinel -1 vì tất cả bị mask trong preprocessing. Phát hiện trùng chính xác không tương đương loại trừ mọi bản sao gần giống hoặc mọi lỗi ID bệnh nhân.","",
            "## Thí nghiệm train/validation — không chấm model trên test","",
            "Đầu phân biệt miền có một quan sát/ bệnh nhân (trung vị đặc trưng), 5-fold out-of-fold; chỉ dùng train và validation. AUC gần 0,5 không chứng minh phân phối bằng nhau; AUC cao là bằng chứng đặc trưng đã đo phân biệt được hai nhóm. CI resample bệnh nhân từ dự đoán OOF cố định, không refit từng bootstrap.",""])
        d=[{"version":r["version"],"head":r["model"],"patient_OOF_AUC":r["patient_oof_auc"],
            "CI_low":r["conditional_bootstrap_auc_ci95"][0],"CI_high":r["conditional_bootstrap_auc_ci95"][1]} for r in domain]
        lines.extend([table(pd.DataFrame(d)),"",
            "Probe học nhãn: chuẩn hóa đặc trưng bằng train, Ridge cố định alpha=10 dự đoán sáu soft targets rồi clip/chuẩn hóa; so prior phân bố train trên validation. Một cấu hình, không tuning và không thay backbone chính. CI bootstrap chênh KL theo bệnh nhân.",""])
        p=[{"version":r["version"],"prior_val_KL":r["prior_validation"]["mean_kl"],"probe_val_KL":r["ridge_validation"]["mean_kl"],
            "probe_minus_prior":r["ridge_minus_prior_kl"],"CI_low":r["patient_bootstrap_difference_ci95"][0],"CI_high":r["patient_bootstrap_difference_ci95"][1]} for r in probes]
        lines.extend([table(pd.DataFrame(p)),"",
            "Ridge không tối ưu trực tiếp KL và cần clip xác suất; nó có thể không hơn prior. Đã báo riêng thêm một đầu softmax tuyến tính với soft-label CE/KL + L2=0,001, tối đa 150 vòng L-BFGS, cùng cấu hình cho mọi split, không tuning. Cả hai đầu đều được báo, không chọn/bỏ đầu theo điểm đẹp:",""])
        second=[]
        for r in probes:
            if "second_fixed_softmax_head" not in r:continue
            p=r["second_fixed_softmax_head"]
            second.append({"version":r["version"],"softmax_val_KL":p["validation"]["mean_kl"],
                "softmax_minus_prior":p["softmax_minus_prior_kl"],"CI_low":p["patient_bootstrap_difference_ci95"][0],
                "CI_high":p["patient_bootstrap_difference_ci95"][1],"optimizer_converged":p["optimizer_success"]})
        if second:lines.extend([table(pd.DataFrame(second)),""])
        lines.extend(["Probe chỉ kiểm tra tín hiệu học được bằng các đầu đơn giản trong ngân sách đã khai báo. Không chứng minh CNN sẽ đạt cùng mức KL, không dùng để chọn lại test và không đưa vào bảng backbone chính của nhóm.",""])
    lines.extend(["## Tái lập và sử dụng","",
        "1. Giữ nguyên mapping/checksum đã phát hành, cả năm dùng cùng bản. Các notebook cũ được giữ trong notebooks/archive/.",
        "2. Phiên bản split mới cần train lại từ đầu: checkpoint cũ có thể đã thấy bệnh nhân thuộc test mới.",
        "3. Validation chọn checkpoint. Test nội bộ chỉ đánh giá sau khi khóa cả năm cấu hình, báo KL theo đoạn và phân tích theo bệnh nhân; không chọn split/seed theo điểm đẹp.",
        "4. Kaggle là đánh giá bổ sung trên test ẩn; không cần lấy nhãn ẩn để làm phân tích nội bộ.","",
        "```powershell\npython scripts/extract_split_diagnostics.py --data-root D:/Datasets/hms-harmful-brain-activity-classification --output runs/new_split_audit --workers 4\npython scripts/validate_split_distribution.py --data-root D:/Datasets/hms-harmful-brain-activity-classification --cache runs/new_split_audit --output reports/new_split_audit\npython scripts/write_split_validation_report.py --reports reports/new_split_audit\n```","",
        "Các bảng tổng hợp không chứa EEG thô hoặc dự đoán test của model. Hình [split_comparison.png](split_comparison.png) đối chiếu nhãn, high-vote conditional và số đoạn/bệnh nhân.","",
        "Phương pháp tham khảo: [scikit-learn — grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [SciPy — KS statistic và giả định mẫu độc lập](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html).",""])
    (root/"REPORT_VI.md").write_text("\n".join(lines),encoding="utf-8")
    print(root/"REPORT_VI.md")


if __name__=="__main__":
    main()
