"""Build the standalone Vietnamese team notebook from the reviewed common code."""
from pathlib import Path
import ast
import json
import textwrap
import base64
import zlib
import sys
import runpy

if __name__ == "__main__" and "--legacy-v6" not in sys.argv:
    runpy.run_path(str(Path(__file__).resolve().parent/"build_competition_notebooks.py"), run_name="__main__")
    raise SystemExit(0)

ROOT = Path(__file__).resolve().parents[1]
cells = []
OFFICIAL_DIR = ROOT / "artifacts/hms_shared_split_v6_hybrid"
OFFICIAL = None
if (OFFICIAL_DIR/"split_manifest.json").is_file() and (OFFICIAL_DIR/"train_folds.csv").is_file():
    audit_status = None
    if (OFFICIAL_DIR/"signal_quality_status.json").is_file():
        candidate = json.loads((OFFICIAL_DIR/"signal_quality_status.json").read_text(encoding="utf-8"))
        if candidate.get("scope")=="full" and candidate.get("structural_errors")==0:
            audit_status = candidate
    OFFICIAL = {
        "manifest": json.loads((OFFICIAL_DIR/"split_manifest.json").read_text(encoding="utf-8")),
        "audit": audit_status,
        "signal": {key:value for key,value in json.loads((OFFICIAL_DIR/"split_design_status.json").read_text(encoding="utf-8")).items() if key in {"selection","budget_seconds","accepted_swaps","before_max_abs_smd","after_max_abs_smd","after_median_abs_smd","after_above_point2","full_distribution_equivalence_proven","signal_used_to_design_split"}},
        "mapping": base64.b64encode(zlib.compress((OFFICIAL_DIR/"train_folds.csv").read_bytes(),9)).decode("ascii"),
    }


def md(text):
    cells.append({"cell_type":"markdown", "metadata":{}, "source":textwrap.dedent(text).strip().splitlines(True)})


def code(text, tag=None):
    cells.append({"cell_type":"code", "metadata":{"tags":[tag]} if tag else {},
                  "source":textwrap.dedent(text).strip().splitlines(True), "outputs":[], "execution_count":None})


def inline_module(name):
    source = (ROOT/"src"/"hms_eeg"/f"{name}.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    removed = set()
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.level or node.module == "__future__"):
            removed.update(range(node.lineno, node.end_lineno+1))
    return "\n".join(line for n,line in enumerate(source.splitlines(),1) if n not in removed)


md('''
# Notebook chung cho năm mô hình HMS

**Mục tiêu:** cùng split 90/5/5, preprocessing và hybrid loss thử nghiệm; validation/early stopping dùng KL thuần.
Mỗi người chỉ thay `build_model()`; notebook chứa toàn bộ code cần thiết, không cần clone repo.
Đơn vị dự đoán là **một `label_id`**, đơn vị độc lập để chia tập là **bệnh nhân `patient_id`**.
Đầu vào `(B,4,100,300)` → backbone → **6 logits** → phân bố phiếu chuyên gia.

**Trạng thái 05/12/2026 — v6 90/5/5:** dữ liệu thật đã được tải từ ZIP HMS, chia theo bệnh nhân và audit trước khi phát hành.
Notebook phát hành kèm bản đồ ID/fold đã khóa; mọi thành viên dùng cùng bản, không tự chia lại.
Chưa huấn luyện backbone và chưa đánh giá model trên test.
`DEMO_MODE=True` chỉ để kiểm thử phần mềm bằng dữ liệu tổng hợp; không đưa số đó vào báo cáo BTL.

## 1. Đối chiếu báo cáo và quyết định chung

| Nguồn được đọc | Nội dung dùng được | Việc còn thiếu |
|---|---|---|
| Bao_cao_Loss_HMS.docx | Nhãn phiếu mềm, KL chính; Soft CE và KL cùng gradient | Chạy kiểm tra và train trên split chung; Hard CE chỉ làm ablation phụ |
| Báocao.docx | Crop 600 giây theo offset, bốn vùng, mask → log1p → quantile 99,5% → Z-score từng cửa sổ | Báo cáo ghi kiểm tra ít mẫu; cần audit toàn tập, tích hợp split chính thức và đo KL validation |
| Khao_sat_mo_hinh_HMS_EEG_2026.docx | Phân biệt single model/ensemble; lưu ý tiền huấn luyện và rò rỉ | VIPEEGNet/CBraMod/MORGOTH/fusion có đầu vào khác; chưa có kết quả nội bộ để xếp hạng |
| 03_spectrogram_dataset.ipynb | Có code xử lý, loader, loss và test | Bản được gửi có 46 cell và không lưu output; không coi các chữ PASS trong code là bằng chứng đã chạy |

Nội dung tài liệu là tư liệu tham khảo. Các đề xuất “chạy fusion”, “đổi loss”, “lọc nhiều phiếu” trong báo cáo
không tự trở thành yêu cầu của thí nghiệm chính. Giao thức này ưu tiên yêu cầu hiện tại: **chỉ khác backbone**.

**Thay đổi theo yêu cầu nhóm 05/12/2026:** loss train thử nghiệm mới là KL + 0,10 Hard CE + 0,05 Focal (gamma=2).
Hai hạng phụ chỉ áp dụng khi ≥10 phiếu và q(consensus)≥0,8; chia trung bình trên toàn batch, không chia riêng số mẫu được chọn.
Các hệ số là điểm bắt đầu chưa có kết quả HMS, không được gọi là đã tốt hơn KL. Đây là mở rộng của nhóm, không phải kết luận trong báo cáo loss gốc.
Soft CE chỉ ghi log để đối chiếu, không cộng thêm vào objective. Mọi mẫu, kể cả ít phiếu hoặc bất đồng, vẫn đóng góp KL.
Validation và early stopping dùng KL thuần trên toàn bộ validation. Không so tổng hybrid train loss trực tiếp với val KL.

KL: `mean_i sum_c q_ic log(q_ic/p_ic)`, với `q = vote/sum(vote)` và `p = softmax(logits)`.
Soft CE = KL + entropy(q); cùng gradient khi target, trọng số và reduction giống nhau.
Không chia hai người chạy Soft CE và KL như hai phương pháp độc lập. Không gán điểm Kaggle trong tài liệu cho model nhóm tự train.
''')
md('''
## 2. Phân công năm người

Phân công đã chốt theo thứ tự: Tiến, Nhương, Thảo, Mạnh, Kiên. Cả năm đều chạy cùng notebook.

| Người | Backbone / tên triển khai | Vai trò đối chiếu |
|---|---|---|
| Tiến | `small_cnn`: 3 khối Conv2d → GroupNorm/ReLU → Pool, global average pool → Linear(6) | Baseline gọn từ đầu; thêm prior phân bố train để kiểm tra |
| Nhương | `resnet18` | CNN residual; `in_chans=4`, `num_classes=6` |
| Thảo | `efficientnet_b0` | Backbone gọn gần hướng EfficientNet đã khảo sát |
| Mạnh | `tf_efficientnetv2_b3` | Đối chiếu họ EfficientNetV2 của tài liệu VIPEEGNet |
| Kiên | `convnext_tiny` | Đối chiếu họ ConvNeXt xuất hiện trong khảo sát hệ thống mạnh |

Mạnh dùng **EfficientNetV2-B3 trên phổ Kaggle**, không gọi đây là tái lập VIPEEGNet: VIPEEGNet có EEG-to-image và xử lý vùng trung tâm riêng.
CBraMod, MORGOTH, WaveNet/1D CNN, Attention-Mamba và HMS-CAF là hướng mở rộng sau bảng chính vì cần EEG thô,
adapter, nguồn weights hoặc fusion khác. Muốn so các hệ thống đó phải thiết kế thí nghiệm riêng,
giữ split/nhãn/metric chung và ghi rõ đầu vào khác; kiểm tra trùng bệnh nhân với nguồn tiền huấn luyện.

**Điều kiện bảng chính:** tất cả khởi tạo ngẫu nhiên (`pretrained=False`), cùng input, loss, seed 42, AdamW,
learning rate 3e-4, weight decay 1e-2, batch 16, tối đa 15 epoch, patience 4, không augmentation, không lọc phiếu,
không class weighting, không ensemble/calibration. Chọn checkpoint bằng KL validation nhỏ nhất.
Đây là so sánh kiến trúc dưới ngân sách cố định, chưa phải tối ưu khả năng tối đa mỗi kiến trúc.
Chạy một seed trước; nếu đủ GPU, cả năm cùng chạy thêm seed 43 và 44. Không chỉ chọn seed có điểm đẹp.
Nếu OOM, thống nhất batch mới cho cả bảng hoặc dùng gradient accumulation có ghi rõ; không tự thay preprocessing.

Mỗi người giao `build_model`, tên/phiên bản kiến trúc, số tham số, cấu hình, history, checkpoint,
`predictions_val.csv` theo `label_id`, KL/F1, thời gian và GPU. Cùng nhau khóa cả năm cấu hình trước khi mở test.
''')
md('''
## 3. Cách dùng và cấu hình

1. Đăng nhập Kaggle, mở [HMS](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification),
   vào **Rules** và chọn **Join Competition / I Understand and Accept** nếu tài khoản chưa có quyền dữ liệu.
   Tên nút có thể khác vì cuộc thi đã đóng. Từng thành viên tự đọc và chấp nhận điều khoản bằng tài khoản của mình.
2. Tạo notebook hoặc chọn **Import Notebook / Upload Notebook**, tải file này lên. Trong editor mở
   **Input → Add Input** (một số giao diện ghi **Add Data**), tìm **HMS - Harmful Brain Activity Classification**
   ở mục Competitions rồi **Add**. Phải có `train.csv` và `train_spectrograms/` trong `/kaggle/input`.
   Nếu báo thiếu quyền/403, kiểm tra đúng tài khoản, rules và quyền truy cập competition; không dùng token ghi thẳng vào code.
3. Không upload lại ZIP 19,76 GB lên Kaggle và không giải nén 26,40 GB vào `/kaggle/working`.
   Gắn trực tiếp competition để dữ liệu chỉ đọc ở `/kaggle/input`; `/kaggle/working` dành cho output.
4. **Giữ `CREATE_SPLIT=False`. Split chính thức đã nhúng trong notebook**, được giải mã ra `SPLIT_DIR` và kiểm tra SHA-256.
   Không cần gắn dataset split riêng hoặc chia lại; chỉ cần gắn dữ liệu HMS gốc.
   Bản tương đương trong repo ở `artifacts/hms_shared_split_v6_hybrid/`. Không chép Parquet thành ba bộ train/val/test.
5. Chạy các cell audit/loader/loss; triển khai `build_model` theo mục 10. Bật `RUN_TRAIN` khi sẵn sàng.
   Muốn chỉ kiểm tra dữ liệu, giữ `RUN_TRAIN=False`, `RUN_FINAL=False`: không tạo/chạy backbone hoặc optimizer.
6. Test chỉ dùng sau khi khóa cả bảng. Fit mới trên folds 1–9 (95% dữ liệu), số epoch lấy từ lần development đã chốt;
   không early stopping trên test. Không dùng test Kaggle thiếu nhãn để tính điểm nội bộ.

Thư viện: Python 3.10+, numpy, pandas, pyarrow, scikit-learn, matplotlib, torch.
Nếu triển khai tên model có sẵn bằng timm, cài thêm `timm` và phiên bản torchvision khớp torch;
kiểm tra tên bằng `timm.list_models()` rồi khóa cùng phiên bản cho nhóm. Notebook không tự cài/gỡ gói.

Khi train, chọn **Session options / Settings → Accelerator → GPU** nếu tài khoản có quota, kiểm tra `torch.cuda.is_available()`.
Dùng **Save Version → Save & Run All** để lưu checkpoint/CSV/hình trong output; mỗi người nhận đúng phiên bản notebook này.
Chạy trên máy hiện tại: `DATA_ROOT` có thể để tự nhận `D:/Datasets/hms-harmful-brain-activity-classification` hoặc đặt đường dẫn riêng.
Hướng dẫn thao tác đối chiếu [Kaggle Notebook docs](https://www.kaggle.com/docs/notebooks).
''')
code("OFFICIAL_EXPECTED_SHA256 = " + repr(OFFICIAL["manifest"]["fold_sha256"] if OFFICIAL else None) + "\n" + '''
from pathlib import Path
import json
import os

DEMO_MODE = False
DATA_ROOT = None  # ví dụ Path(r"D:/HMS") hoặc /kaggle/input/...; None = tìm HMS trên Kaggle
CREATE_SPLIT = False  # đã có split chính thức; cả năm người giữ False
SPLIT_DIR = Path("/kaggle/working/hms_shared_split_v6_hybrid" if Path("/kaggle").exists() else "runs/hms_shared_split_v6_hybrid")
EXPECTED_SPLIT_SHA256 = OFFICIAL_EXPECTED_SHA256  # đã pin trong bản phát hành
EXISTING_FOLDS = None  # Path tới fold chính thức nếu nhóm đã chốt trước đó
OUT_DIR = Path("/kaggle/working/hms_shared_outputs_v6_hybrid" if Path("/kaggle").exists() else "runs/hms_shared_outputs_v6_hybrid")
RUN_FULL_SIGNAL_AUDIT = False  # full audit đã làm chung; True nếu muốn chạy lại ở máy này
RUN_TRAIN = False
RUN_FINAL = False
UNLOCK_TEST = False
MODEL_NAME = "small_cnn"  # đổi theo người phụ trách
SEED = 42
FINAL_EPOCHS = None  # điền best_epoch từ development đã chốt; không chọn bằng test
''', "configuration")
md('''
## 4. Nhãn, metric và xử lý spectrogram dùng chung

Code sau được đóng gói từ repo; thứ tự lớp cố định SZ, LPD, GPD, LRDA, GRDA, Other.
`expert_consensus` dùng cho F1/confusion matrix; không thay nó bằng argmax phiếu khi hòa phiếu.
KL dùng cả sáu tỷ lệ phiếu. Không smoothing target hoặc cân trọng số số phiếu trong bảng chính.

Crop giữ `[offset, offset+600)` giây. Lưới hiện hành giả định tâm bin thời gian `1,3,5,...` với bước 2 giây,
kể cả offset lẻ. Mốc mất được reindex thành NaN đúng vị trí. Nếu dữ liệu không theo lưới, dừng để kiểm tra;
không sửa timestamp hoặc cắt từ đầu file một cách ngầm định. Cửa sổ rỗng bị từ chối.
Thứ tự vùng `LL,RL,LP,RP`; mỗi vùng 100 bin sắp theo **giá trị tần số**, không sắp chuỗi.

Mask bỏ NaN/Inf/số âm khỏi thống kê → log1p → clip phân vị 0.995 → Z-score riêng từng vùng/cửa sổ → điền 0.
Kênh hằng hoặc toàn lỗi thành 0; audit phải báo tần suất những trường hợp này. Không thêm bước resize, montage hay lọc EEG thô.
Đây là chuẩn hóa **từng mẫu**, tính từ chính input của mẫu đó, có thể áp dụng lúc suy luận, không fit từ tập test.
Nếu đổi sang chuẩn hóa toàn tập, mọi tham số phải fit chỉ trên train rồi đóng băng. Giữ nguyên phương pháp cho cả năm người.
''')
for name in ("constants", "targets", "evaluation", "spectrogram_dataset", "split_design", "split_design_v5", "split_design_v6", "losses"):
    code(inline_module(name))
md('''
## 5. Split v6 — 90% train / 5% validation / 5% test theo bệnh nhân

Bản phát hành 05/12/2026. Giữ nguyên bệnh nhân; kiểm tra độc lập EEG/spectrogram ID và exact-window hash.
Fold 0 là test, fold 1 là validation; folds 2–9 là tám nhóm lưu trữ bên trong train 90%, **không phải tám lượt CV**.
Chỉ train một model development cho mỗi người. Mapping đã nhúng, giữ `CREATE_SPLIT=False`.

| Phần | Mẫu | Bệnh nhân | Tỷ lệ |
|---|---:|---:|---:|
| Train | theo manifest | theo manifest | ~90% |
| Validation | theo manifest | theo manifest | ~5% |
| Test nội bộ | theo manifest | theo manifest | ~5% |

Chọn membership bằng metadata và 48 đặc trưng tín hiệu (toàn bộ/trong từng lớp, theo đoạn/trung vị bệnh nhân),
không dùng dự đoán model hay điểm KL/F1. Đây là benchmark nội bộ được cân có chủ đích, không phải test ngoài độc lập.
Cân hard/soft label, số phiếu và agreement theo lớp; trần chi phối một bệnh nhân/lớp 35%, N hiệu dụng ≥10
ở holdout. Các điều kiện phụ số bệnh nhân/lớp ±60%, strata độ dài ±50% quanh mục tiêu, có floor/ceil.
Chỉ số N hiệu dụng mô tả mức tập trung đoạn, không xác nhận số quan sát độc lập hoặc đủ lực thống kê.

Tín hiệu vẫn có khác biệt; bảng trạng thái ở mục 6 ghi mức lệch thực tế. Không cam kết P(X,Y) giống hệt nhau,
không tuyên bố đã đạt mục tiêu |SMD|≤0,2 ở mọi đặc trưng và không cam kết không overfitting.
Mapping v3/v4/v5 và notebook cũ giữ trong archive. **V6 phải train mới**, không resume trọng số cũ:
checkpoint cũ đã nhìn thấy một số bệnh nhân test mới. Train lại không xóa lịch sử phát triển này; phải báo giới hạn.

**Quy ước bắt buộc cho cả năm người:** validation sau mỗi epoch với eval/no_grad, chọn `best.pt` theo
KL validation thấp nhất, early stopping khi 4 epoch liên tiếp không cải thiện, tối đa 15 epoch.
Không thay early stopping riêng cho một backbone hoặc dùng test để chọn epoch/cấu hình.
Sau khi khóa cả bảng, final fit mới trên 95% (folds 1–9), số epoch chốt từ validation, rồi đánh giá test đã khóa.
''')
code(inline_module("shared_protocol") + "\nuse_protocol_v6_hybrid()")
code("OFFICIAL_MANIFEST = " + repr(OFFICIAL["manifest"] if OFFICIAL else None) + "\n" +
     "OFFICIAL_AUDIT = " + repr(OFFICIAL["audit"] if OFFICIAL else None) + "\n" +
     "OFFICIAL_SIGNAL_BALANCE = " + repr(OFFICIAL["signal"] if OFFICIAL else None) + "\n" +
     "OFFICIAL_MAPPING_ZLIB = " + repr(OFFICIAL["mapping"] if OFFICIAL else None), "official-split")
code('''
OUT_DIR.mkdir(parents=True, exist_ok=True)
if DEMO_MODE:
    print("DỮ LIỆU TỔNG HỢP — CHỈ KIỂM THỬ CODE, KHÔNG PHẢI HMS")
    PROTOCOL.clear()
    PROTOCOL.update(copy.deepcopy(LEGACY_PROTOCOL_V5))
    DATA_ROOT = make_demo_data(OUT_DIR / "synthetic_data")
    # Demo có namespace riêng, không ghi đè split thật.
    SPLIT_DIR = OUT_DIR / "synthetic_split"
    CREATE_SPLIT, EXPECTED_SPLIT_SHA256, EXISTING_FOLDS = True, None, None
elif DATA_ROOT is None:
    candidates = [p.parent for p in Path("/kaggle/input").rglob("train.csv")
                  if (p.parent / "train_spectrograms").is_dir()]
    if not candidates and Path("D:/Datasets/hms-harmful-brain-activity-classification/train.csv").is_file():
        candidates = [Path("D:/Datasets/hms-harmful-brain-activity-classification")]
    if len(candidates) != 1:
        raise FileNotFoundError("Hãy đặt DATA_ROOT trỏ đúng HMS; không tự chọn khi thiếu hoặc có nhiều dataset")
    DATA_ROOT = candidates[0]
DATA_ROOT = Path(DATA_ROOT)
SPEC_DIR = DATA_ROOT / "train_spectrograms"
metadata = pd.read_csv(DATA_ROOT / "train.csv")
validate_shared_metadata(metadata)
check_spec_files(metadata, SPEC_DIR)
if not DEMO_MODE and OFFICIAL_MANIFEST:
    if CREATE_SPLIT:
        raise RuntimeError("Split đã khóa. Giữ CREATE_SPLIT=False, không tạo split khác cho từng model")
    restore_official_split(SPLIT_DIR, OFFICIAL_MAPPING_ZLIB, OFFICIAL_MANIFEST, EXPECTED_SPLIT_SHA256)
frame, split_manifest = freeze_or_load_split(metadata, SPLIT_DIR,
    create=CREATE_SPLIT, expected_sha256=EXPECTED_SPLIT_SHA256, existing_folds=EXISTING_FOLDS)
print("Metadata rows:", len(frame), "Patients:", frame.patient_id.nunique())
print("Fold SHA-256 bàn giao:", split_manifest["fold_sha256"])
print("Protocol:", split_manifest["protocol_sha256"])
display(pd.crosstab(frame.fold, frame.split))
SHARED_AUDIT_VALID = bool(not DEMO_MODE and OFFICIAL_AUDIT
    and OFFICIAL_AUDIT["metadata_sha256"]==split_manifest["metadata_sha256"]
    and OFFICIAL_AUDIT["fold_sha256"]==split_manifest["fold_sha256"]
    and OFFICIAL_AUDIT["checked_rows"]==len(frame) and OFFICIAL_AUDIT["structural_errors"]==0)
if SHARED_AUDIT_VALID:
    display(OFFICIAL_AUDIT)
    print("Full audit chung khớp metadata/split; không cần mỗi thành viên chạy lại toàn bộ")
''')
md('''
## 6. Khảo sát phân phối và kiểm tra rò rỉ

Các bảng dùng toàn bộ metadata chỉ để kiểm kê giao thức. Hình tín hiệu minh họa ở phần sau chỉ lấy từ train.
Không cần “cân bằng tuyệt đối” số mẫu sáu lớp giữa các tập: giữ gần phân bố gốc giúp đánh giá khách quan hơn.
Không undersample/oversample trước chia; bảng chính dùng toàn bộ dòng hợp lệ, shuffle train, không sampler cân lớp.
Phân bố phiếu trung bình theo đoạn khác tỷ lệ tổng phiếu toàn tập; notebook báo cả hai để tránh nhầm.

**V6 đã cân cả nhãn và tín hiệu khi chọn split.** Trạng thái tín hiệu công bố được in bên dưới;
63 tiêu chí metadata giữa ba cặp phải đạt. Các số này không phải model score và không bảo đảm hoàn toàn cùng phân phối.
Cache audit toàn bộ 106.800 cửa sổ được xác minh checksum; phiên Kaggle đọc lại 64 cửa sổ train/validation.
Log v3/v5 cũ phải giữ đúng nhãn phiên bản, không ghép vào bảng kết quả v6.
''')
code('''
audit = split_audit(frame)
audit.to_csv(OUT_DIR / "split_audit.csv", index=False)
coverage = patient_coverage_audit(frame)
coverage.to_csv(OUT_DIR / "patient_coverage_audit.csv",index=False)
display(coverage)
pairwise = pairwise_distribution_audit(frame)
pairwise.to_csv(OUT_DIR / "pairwise_design_acceptance.csv",index=False)
display(pairwise)
display(OFFICIAL_SIGNAL_BALANCE)
print("Residual signal differences remain; see published max/median SMD. Test is locked.")
assert pairwise.within_design_tolerance.all(), "Các tập chưa đạt ngưỡng cân bằng metadata chung"
print("PASS các ngưỡng metadata từng cặp; không phải bằng chứng toàn bộ P(X,Y) giống hệt nhau")
display(audit)
display(frame.groupby(["split","patient_id"]).size().groupby(level=0).describe())
display(frame.groupby("split")[["spectrogram_label_offset_seconds"]].describe())
vote_totals = frame.groupby("split")[list(VOTE_COLUMNS)].sum()
display(vote_totals.div(vote_totals.sum(axis=1), axis=0).rename_axis("total_vote_mass"))
for group in ("patient_id","eeg_id","spectrogram_id"):
    assert frame.groupby(group).fold.nunique().eq(1).all(), group
print("PASS: patient/eeg/spectrogram IDs không giao nhau giữa các fold")
print("Metadata consensus differs from vote argmax (including ties):",
      int((consensus_indices(frame.expert_consensus) != normalized_votes(frame).argmax(axis=1)).sum()))

import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(13,4), constrained_layout=True)
for split in ("train","val","test"):
    part = audit.set_index("split").loc[split]
    axes[0].plot(CLASS_NAMES,[part[f"{c}_fraction"] for c in CLASS_NAMES],marker="o",label=split)
    axes[1].plot(CLASS_NAMES,[part[f"{c}_soft_mean"] for c in CLASS_NAMES],marker="o",label=split)
axes[0].set_title("Consensus distribution by segment")
axes[1].set_title("Mean soft target by segment")
for ax in axes:
    ax.set_ylabel("Proportion")
    ax.legend()
fig.savefig(OUT_DIR / "split_distributions.png", dpi=150)
plt.show()
plt.close(fig)
''')
md('''
### Kiểm tra dữ liệu trước khi train — không chạy model

Cell dưới đọc lại 64 cửa sổ train/validation đã công bố, kiểm tra nguồn tín hiệu bằng hash thô, shape,
giá trị hữu hạn, mask và nhãn theo `label_id`; đồng thời kiểm tra ID, 63 tiêu chí metadata và công thức KL.
Không đọc tín hiệu test, không tạo model, optimizer hay cập nhật trọng số.

Hash chuẩn hóa được ghi để đối chiếu; khác biệt số học giữa CPU/NumPy có thể làm hash chuẩn hóa khác dù
nguồn tín hiệu đúng, nên hash thô mới là điều kiện dừng. Kiểm tra này không thay audit toàn bộ tín hiệu.
Tệp `data_preflight.json` và `preflight_*_checks.csv` được lưu cùng output để nhóm đối chiếu.
''')
code(inline_module("data_checks"))
code("PUBLISHED_PREFLIGHT_WINDOWS = " + repr(json.loads(
    (OFFICIAL_DIR/"preflight_windows.json").read_text(encoding="utf-8"))) + "\n" + '''
preflight_summary = data_preflight(frame, SPEC_DIR, OUT_DIR,
    expected_windows=None if DEMO_MODE else PUBLISHED_PREFLIGHT_WINDOWS)
display(preflight_summary)
print("PASS kiểm tra dữ liệu/loss; không phải điểm model hoặc bằng chứng mọi phân phối giống nhau")
''', "data-preflight")
md('''
## 7. Audit chất lượng tín hiệu và hình minh họa

Full audit chung đã được thực hiện trước khi phát hành; trạng thái được nhúng và đối chiếu hash.
Mặc định vẫn đọc tối đa 12 mẫu **train** trên máy từng người để smoke test, không suy ra chất lượng toàn tập từ 12 mẫu này.
Đặt `RUN_FULL_SIGNAL_AUDIT=True` để kiểm tra mọi cửa sổ sau khi chốt quy tắc; chỉ tổng hợp lỗi kỹ thuật ở test,
không xem dạng sóng test để thiết kế phương pháp. Kết quả phải ghi phạm vi `sampled_train` hay `full`.
Không tự bỏ mẫu bị lỗi: nếu có lỗi cấu trúc, điều phối viên xử lý nguồn dữ liệu rồi phát hành manifest mới cho cả nhóm.
Không lọc ít phiếu hoặc thiếu nhiều riêng cho từng model. Audit thiếu/constant giúp ghi giới hạn và phân tích nhóm chất lượng.
Lưu ý: kiểm tra ID không phát hiện bản sao tín hiệu được đổi tên. Nếu dữ liệu được sao chép/ghép từ nhiều nguồn,
cần thêm checksum nội dung và xác minh bệnh nhân gốc trước khi đóng băng; không tuyên bố đã loại mọi kiểu rò rỉ.
''')
code('''
scope = frame if RUN_FULL_SIGNAL_AUDIT else frame[frame.split.eq("train")].head(12)
quality = signal_quality_audit(scope, SPEC_DIR)
quality.to_csv(OUT_DIR / "signal_quality.csv", index=False)
quality_status = {"scope": "full" if RUN_FULL_SIGNAL_AUDIT else "sampled_train",
                  "checked_rows": len(scope), "total_rows": len(frame),
                  "structural_errors": int(quality.error.notna().sum())}
(OUT_DIR / "signal_quality_status.json").write_text(json.dumps(quality_status,indent=2),encoding="utf-8")
display(quality_status)
display(quality.groupby("split").agg(rows=("label_id","size"), errors=("error","count")))
if quality.error.notna().any():
    display(quality[quality.error.notna()].head())
    raise ValueError("Structural signal errors: resolve centrally; do not drop IDs per model")
display(quality.groupby("split")[["invalid_fraction","empty_channels","constant_channels"]].describe())

example = frame[frame.split.eq("train")].iloc[0]
raw = make_raw_tensor(pd.read_parquet(SPEC_DIR / f"{int(example.spectrogram_id)}.parquet"),
                      float(example.spectrogram_label_offset_seconds))
x = normalize_spectrogram(raw)
fig, axes = plt.subplots(4, 2, figsize=(13,9), constrained_layout=True)
for c, region in enumerate(("LL","RL","LP","RP")):
    axes[c,0].imshow(np.log1p(np.where(np.isfinite(raw[c]) & (raw[c]>=0),raw[c],np.nan)),
                     origin="lower", aspect="auto")
    axes[c,1].imshow(x[c], origin="lower", aspect="auto")
    axes[c,0].set_ylabel(f"{region} frequency bin")
axes[0,0].set_title("Log power before clipping/normalization")
axes[0,1].set_title("Common normalized input")
for ax in axes[-1]:
    ax.set_xlabel("2-second time bin within selected window")
fig.suptitle(f"TRAIN label_id={int(example.label_id)}, offset={example.spectrogram_label_offset_seconds}s")
fig.savefig(OUT_DIR / "train_spectrogram_example.png", dpi=150)
plt.show()
plt.close(fig)
''')
md('''
## 8. DataLoader và loss chung

Development loader chỉ chứa train/validation; chưa tạo test loader. Validation không shuffle, không augmentation,
không drop_last. Dùng `num_workers=0` cho khả năng chạy trên Windows/Kaggle; có thể tăng đồng bộ sau khi đo I/O.
Loader giữ `label_id` và target đúng dòng, không dùng ID bệnh nhân/EEG làm feature cho model.
Loss nhận logits, không softmax hai lần; `batchmean` tránh chia thêm số lớp khi dùng KL.
''')
code('''
seed_everything(SEED)
train_loader, val_loader = create_loaders(frame, SPEC_DIR, seed=SEED)
batch = next(iter(train_loader))
assert batch["inputs"].shape[1:] == (4,100,300)
assert torch.isfinite(batch["inputs"]).all()
assert torch.allclose(batch["target_probs"].sum(dim=1),torch.ones(len(batch["label_id"])),atol=1e-5)
print({k:tuple(v.shape) for k,v in batch.items()})
if isinstance(PROTOCOL["loss"], dict):
    with torch.inference_mode():
        check_logits = torch.linspace(-1,1,len(batch["label_id"])*6).reshape(-1,6)
        loss_check = hybrid_loss_components(check_logits,batch["target_probs"],batch["consensus"],batch["vote_count"],config=PROTOCOL["loss"])
    loss_preflight = {"scope":"literal_logits_real_targets_no_model", "config":PROTOCOL["loss"],
                     "components":{k:float(v) for k,v in loss_check.items()}}
    (OUT_DIR/"loss_preflight.json").write_text(json.dumps(loss_preflight,indent=2),encoding="utf-8")
    display(loss_preflight)
if RUN_TRAIN:
    print(loss_smoke_test())  # gradient trên logits cố định, không cập nhật model
else:
    print("KL formula error:", preflight_summary["loss_formula_absolute_error"])
''')
md('''
## 9. Prior baseline không học từ tín hiệu

Dự đoán trung bình soft target của **train folds 2–9** cho mọi mẫu validation. Đây là mốc tối thiểu;
không dùng phân bố toàn dữ liệu hoặc phân bố validation để fit prior.
KL chính theo từng đoạn; bổ sung macro-F1/confusion matrix theo consensus. Không diễn giải là chẩn đoán sáu bệnh.
''')
code('''
train_part, val_part = frame[frame.split.eq("train")], frame[frame.split.eq("val")]
prior = normalized_votes(train_part).mean(axis=0)
prior_predictions = pd.DataFrame(np.tile(prior,(len(val_part),1)),columns=VOTE_COLUMNS)
prior_predictions.insert(0,"label_id",val_part.label_id.to_numpy())
prior_metrics = evaluate_predictions(val_part, prior_predictions)
prior_predictions.to_csv(OUT_DIR / "predictions_prior_val.csv",index=False)
(OUT_DIR / "metrics_prior_val.json").write_text(json.dumps(prior_metrics,indent=2),encoding="utf-8")
display(prior_metrics)
''')
md('''
## 10. Hợp đồng backbone và train loop dùng chung

Mỗi người chỉ viết phần thân `build_model()`, trả về `torch.nn.Module`.
`forward(inputs)` nhận float32 `(B,4,100,300)`, trả **logits `(B,6)` hữu hạn**, không trả softmax hoặc tuple.
Tất cả giữ nguyên kích thước, bốn vùng và thứ tự lớp. Không lén resize/đổi kênh/chuẩn hóa trong model.
Khởi tạo từ đầu, không tải HMS pretrained hoặc checkpoint đã nhìn thấy bệnh nhân test.
Với timm, giao diện thường là `timm.create_model(MODEL_NAME, pretrained=False, in_chans=4, num_classes=6)`;
phải kiểm tra forward trước, notebook không cam kết các phiên bản thư viện đều hỗ trợ mọi tên.

Train loop dùng chung hybrid objective, optimizer, clip gradient, seed, epoch và lưu checkpoint.
`train_objective` là tổng hybrid; `train_kl`, `train_soft_ce`, `train_hard_ce_gated`, `train_focal_gated`
và `train_gate_fraction` ghi riêng từng thành phần. `val_kl` vẫn là metric KL thuần, không cộng hạng phụ.
`train_kl` là loss online qua các batch có trọng số đang thay đổi; `val_kl` đo tại checkpoint cuối epoch.
Không coi chênh lệch hai số là phép so sánh train/validation tại cùng checkpoint. Validation tăng có thể
phản ánh overfitting hoặc chênh lệch chưa đo; chỉ đường loss không đủ kết luận split sai. Dùng `best.pt`
theo KL validation thấp nhất, không mặc định dùng trọng số epoch cuối.
Bản cơ sở dùng float32; nếu chuyển AMP phải chuyển đồng bộ và ghi phiên bản/cấu hình cho cả nhóm.
Chưa bật train trước khi model được viết và audit toàn tập đã hoàn tất. Không lấy số smoke test làm kết quả thực nghiệm.
''')
code('''
def build_model():
    # Chỉ thay phần này. Ghi tên kiến trúc và cấu hình chính xác vào báo cáo.
    raise NotImplementedError("Triển khai backbone được phân công: input (B,4,100,300), output 6 logits")

if RUN_TRAIN:
    if not (RUN_FULL_SIGNAL_AUDIT or SHARED_AUDIT_VALID):
        raise RuntimeError("Hoàn tất audit toàn bộ tín hiệu trước lần train chính thức")
    if DEMO_MODE:
        raise RuntimeError("Không chạy thí nghiệm chính thức trên dữ liệu tổng hợp")
    probe = build_model()
    with torch.no_grad():
        result = probe(batch["inputs"][:2])
        assert result.shape == (2,6) and torch.isfinite(result).all()
    del probe
    development_dir = OUT_DIR / f"{MODEL_NAME}_seed{SEED}_development"
    model, development_config = train_common(build_model, frame, SPEC_DIR, development_dir,
        split_manifest, model_name=MODEL_NAME, seed=SEED)
    print("Best epoch:", development_config["best_epoch"])
else:
    print("Chưa train backbone; pipeline dữ liệu và loss đã sẵn sàng để nhóm triển khai")
''')
md('''
## 11. Fit cuối và test nội bộ

Sau khi cả năm đã chốt kiến trúc/cấu hình bằng validation, bật `RUN_FINAL`, đặt `FINAL_EPOCHS`
bằng số epoch đã khóa. Hàm khởi tạo model mới và fit **folds 1–9 (95%)**; không dùng checkpoint development tiếp tục train.
Sau đó `UNLOCK_TEST=True` mới đọc test vào loader. Dùng test đúng một đợt báo cáo cho cả năm mô hình đã chốt;
không chọn mô hình rồi chạy lại hyperparameter dựa trên test. Model lựa chọn chính được xác định bằng validation.
Test có thể báo bảng cả năm; nếu bảng test đổi thứ tự hạng, vẫn báo trung thực và không tuning lại.
Khóa bằng code là quy ước làm việc, không phải cơ chế bảo mật vì cả nhóm giữ metadata có nhãn.

Tham số/thống kê toàn tập nếu được bổ sung về sau phải fit lại trên folds 1–9 trong giai đoạn final.
Chuẩn hóa từng mẫu hiện tại không có tham số toàn tập để fit lại.
''')
code('''
if RUN_FINAL:
    if DEMO_MODE or not (RUN_FULL_SIGNAL_AUDIT or SHARED_AUDIT_VALID):
        raise RuntimeError("Final yêu cầu dữ liệu thật và audit đầy đủ")
    final_dir = OUT_DIR / f"{MODEL_NAME}_seed{SEED}_final"
    final_model, final_config = train_common(build_model, frame, SPEC_DIR, final_dir,
        split_manifest, model_name=MODEL_NAME, seed=SEED, stage="final", final_epochs=FINAL_EPOCHS)
    if UNLOCK_TEST:
        display(evaluate_test_once(final_model, frame, SPEC_DIR, final_dir, unlock=True))
    else:
        print("Đã fit final; test vẫn khóa")
else:
    print("Final fit/test chưa chạy")
''')
md('''
## 12. Những phần phải hoàn thiện trước khi nộp

- **Dữ liệu thật đã kiểm kê:** 106.800 mẫu/1.950 bệnh nhân; provenance và full audit đi kèm bản đồ chính thức.
- **Manifest chung đã khóa:** mọi người xác nhận cùng SHA-256 nhúng trong notebook. Không chép thư mục demo làm split thật.
- **Audit toàn tập:** timestamp, offset, bin tần số, file thiếu, cửa sổ lỗi/rỗng, tỷ lệ thiếu, kênh hằng, phân phối số phiếu/độ đồng thuận.
  Full audit chung xử lý mọi cửa sổ; kiểm tra nội dung trùng/nguồn tiền huấn luyện vẫn cần riêng nếu ghép thêm nguồn hoặc dùng EEG pretrained.
- **Tiền xử lý:** phương pháp TV3 là baseline được chốt chung, chưa chứng minh tối ưu. Nếu làm ablation clipping/normalization,
  chỉ trên validation, chốt một phương pháp rồi chạy lại đồng bộ trước bảng so backbone.
- **Thực nghiệm:** mỗi người viết backbone, smoke forward/backward, thử overfit ít mẫu train để bắt lỗi,
  rồi train đầy đủ; cùng ngân sách tuning và tài nguyên ghi rõ. Không đưa metric overfit/synthetic vào bảng chính.
- **Kết quả:** learning curve, KL chính, macro-F1/balanced accuracy, confusion matrix, số tham số, thời gian/GPU,
  cùng ID đánh giá; KL theo mức đồng thuận/số phiếu/lớp và tỷ lệ thiếu. Giữ `expert_consensus` khi tính F1.
- **Độ bất định:** nếu đủ nguồn lực, chạy 3 seed cho cả năm; bootstrap theo **bệnh nhân** cho CI của chênh lệch KL
  từ dự đoán trên cùng test, không bootstrap từng đoạn như các quan sát độc lập.
- **Báo cáo:** phân loại mẫu EEG, không khẳng định chẩn đoán bệnh; Other không đồng nghĩa hoàn toàn bình thường.
  Tách kết quả nhóm tự chạy với leaderboard/điểm từ bài báo, tách single model và ensemble.

Tệp bàn giao sau khi chạy: `train_folds.csv` + `split_manifest.json`, `split_audit.csv`, hình phân phối,
`signal_quality.csv` + scope, hình train minh họa, và mỗi run có config/history/predictions/checkpoint/metric.
Không có số liệu thật nào được điền trước trong notebook này.

## 13. Nguồn đối chiếu

- [Repository nhóm](https://github.com/kmt74/harmful-brain-activity-classification).
- [HMS data](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) và
  [HMS evaluation](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview/evaluation).
- [scikit-learn StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html):
  cố giữ tỷ lệ lớp trong điều kiện group độc lập, không bảo đảm phân phối giống hệt nhau.
- [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html):
  input log-probability, target probability, `batchmean` cho KL trung bình theo batch.
- [timm model families](https://huggingface.co/docs/timm/models): tra kiến trúc/API, không phải bằng chứng điểm HMS.
- Ba báo cáo Word và notebook TV3 do nhóm cung cấp ngày 30/11/2026; nhận xét ở mục 1 là đối chiếu nội dung,
  không xác nhận mọi trích dẫn/điểm số/weights trong khảo sát mô hình đã tái lập.
''')

md('''
## 14. Đánh giá cuối notebook và tệp bàn giao để tổng hợp

**Giữ nguyên phần cuối này trong notebook của cả năm thành viên.** Development báo validation từ checkpoint
tốt nhất; final báo test từ dự đoán đã xuất sau khi mở khóa. Phần này đọc lại dự đoán, không tự mở test loader
hoặc chạy test thêm lần nữa. Không so số validation của model này với số test của model khác.

Mỗi run xuất thư mục `evaluation/` gồm:

- `summary.csv`: model, seed, split, SHA-256, số mẫu/bệnh nhân, KL, accuracy, macro-F1,
  balanced accuracy, số tham số, epoch, thời gian train và thiết bị.
- `per_class.csv`: precision/recall/F1/support của đủ sáu lớp.
- `confusion_matrix.csv`, `confusion_matrix_normalized.csv` và hình `confusion_matrix.png`.
- `learning_curve.png`, `metrics.json`; predictions có `label_id` nằm tại thư mục run.

Cell cuối ghép các summary đã có thành `results_summary.csv`. Khi tổng hợp năm notebook, nối các file này,
chỉ đối chiếu cùng split, metadata hash và protocol version; giữ riêng seed và development/final.
`evaluation_status.json` ghi `not_run` nếu chưa có model để đánh giá; không tạo điểm giả từ prior hoặc dữ liệu demo.
''')
code('''
completed_reports = []
if RUN_TRAIN:
    completed_reports.append(export_run_evaluation(frame, development_dir))
if RUN_FINAL and UNLOCK_TEST:
    completed_reports.append(export_run_evaluation(frame, final_dir))

status = {"status": "completed" if completed_reports else "not_run",
          "model": MODEL_NAME, "seed": SEED,
          "protocol_version": PROTOCOL["version"], "split_sha256": split_manifest["fold_sha256"],
          "reports": len(completed_reports), "synthetic": DEMO_MODE}
(OUT_DIR / "evaluation_status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
if completed_reports:
    results_summary = pd.DataFrame(completed_reports)
    results_summary.to_csv(OUT_DIR / "results_summary.csv",index=False)
    display(results_summary)
    for report in completed_reports:
        evaluation_dir = OUT_DIR / report["run_id"] / "evaluation"
        display(pd.read_csv(evaluation_dir / "per_class.csv"))
        from IPython.display import Image, display
        display(Image(filename=str(evaluation_dir / "confusion_matrix.png")))
        display(Image(filename=str(evaluation_dir / "learning_curve.png")))
    print("Bàn giao results_summary.csv, các thư mục evaluation/, config và predictions của từng run")
else:
    print("CHƯA CÓ ĐÁNH GIÁ MODEL: chưa chạy development hoặc test vẫn khóa; chưa có điểm để tổng hợp")
display(status)
''', "final-evaluation")

notebook = {"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
             "language_info":{"name":"python","version":"3.11"}},"nbformat":4,"nbformat_minor":5}
if OFFICIAL is None:
    raise FileNotFoundError("Freeze and audit the v6 bundle before building release notebooks")
release_audit = __import__("csv").DictReader((OFFICIAL_DIR/"split_audit.csv").open(encoding="utf-8"))
release_rows = {r["split"]: r for r in release_audit}
for cell in cells:
    if cell["cell_type"] != "markdown":
        continue
    text = "".join(cell["source"])
    for role,title,old in (("train","Train","85.440"),("val","Validation","10.680"),("test","Test nội bộ","10.680")):
        r = release_rows[role]
        actual = f"{int(r['rows']):,}".replace(",", ".")
        patients = f"{int(r['patients']):,}".replace(",", ".")
        if f"| {title} |" in text:
            import re
            text = re.sub(r"\| "+title+r" \|[^\n]+",f"| {title} | {actual} | {patients} | {100*float(r['row_fraction']):.3f}% |",text)
    cell["source"] = text.splitlines(True)

for i, cell in enumerate(cells):
    cell["id"] = f"shared-{i:03d}"
out = ROOT/"notebooks"/"00_shared_hms_pipeline.ipynb"
out.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+"\n",encoding="utf-8",newline="\n")
print(out)
