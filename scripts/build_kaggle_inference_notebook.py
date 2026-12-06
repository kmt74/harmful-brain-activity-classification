"""Build Tien's standalone inference-only Kaggle submission notebook."""
import ast
import json
from pathlib import Path
import textwrap

ROOT=Path(__file__).resolve().parents[1]
cells=[]


def add(kind,text,tag=None):
    cell={"cell_type":kind,"metadata":{"tags":[tag]} if tag else {},
          "source":textwrap.dedent(text).strip().splitlines(True),"id":f"infer-{len(cells):03d}"}
    if kind=="code":cell.update(outputs=[],execution_count=None)
    cells.append(cell)


def module(name):
    text=(ROOT/"src/hms_eeg"/f"{name}.py").read_text(encoding="utf-8")
    removed=set()
    for node in ast.parse(text).body:
        if isinstance(node,ast.ImportFrom) and (node.level or node.module=="__future__"):
            removed.update(range(node.lineno,node.end_lineno+1))
    return "\n".join(line for i,line in enumerate(text.splitlines(),1) if i not in removed)


add("markdown",'''
# Tiến — nộp Small CNN lên Kaggle HMS

**Notebook lịch sử cho checkpoint Small CNN v3–v6 bốn kênh. V7 dùng MODE="submit" ngay trong notebook thành viên hoặc 00, không dùng file này cho checkpoint v7 tám kênh.**

Notebook chỉ nạp trọng số đã train và xuất `submission.csv`; không train, không đọc nhãn test,
không tạo điểm KL/F1 giả. Chấp nhận output Small CNN v3, v4 hoặc v5 có preprocessing/class order tương thích.
Điểm v3 và v4 phải ghi đúng model/version; bảng so sánh nội bộ v5 chỉ dùng model train mới đúng phiên bản split đang đánh giá.

1. Import notebook này. Add Input competition HMS và output của notebook train đã hoàn tất.
2. Giữ Internet OFF; bật GPU nếu có. `MODEL_RUN_DIR=None` tự tìm khi chỉ có một run Small CNN phù hợp.
   Nếu có nhiều run, đặt đường dẫn chính xác tới thư mục chứa config.json và best.pt hoặc final.pt.
3. Save Version → Save & Run All. Xác nhận output `/kaggle/working/submission.csv` có đủ EEG ID, sáu xác suất tổng bằng 1.
4. Trong trang phiên bản đã chạy, chọn Submit to Competition / Late Submission nếu tài khoản có quyền.
   Kaggle chạy lại code với test ẩn; số dòng/EEG ID được đọc động từ test.csv, không hardcode mẫu minh họa.

Điểm Kaggle ghi riêng cùng URL/version và checkpoint SHA; Kaggle không trả nhãn test để tính confusion matrix.
Để phân tích chi tiết, giữ CSV/metric có nhãn từ validation và test nội bộ trong notebook train.
Nguồn: https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification và https://www.kaggle.com/docs/competitions.
''')
add("code",'''
from pathlib import Path
import os
import json
import torch

DATA_ROOT = None
MODEL_RUN_DIR = None
OUT_DIR = Path("/kaggle/working" if Path("/kaggle").exists() else "runs/kaggle_submission")
NUM_WORKERS = min(2,os.cpu_count() or 1) if os.name!="nt" else 0
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
''',"configuration")
for name in ("constants","targets","spectrogram_dataset","small_cnn","kaggle_inference"):
    add("code",module(name))
add("code",'''
if DATA_ROOT is None:
    local = Path(r"D:/Datasets/hms-harmful-brain-activity-classification")
    roots = [p.parent for p in Path("/kaggle/input").rglob("test.csv") if (p.parent/"test_spectrograms").is_dir()] if Path("/kaggle/input").exists() else []
    if local.is_dir() and not Path("/kaggle").exists():
        roots.append(local)
    if len(roots)!=1:
        raise ValueError("Đặt DATA_ROOT tới competition HMS có test.csv và test_spectrograms/")
    DATA_ROOT = roots[0]
DATA_ROOT = Path(DATA_ROOT)
if MODEL_RUN_DIR is None:
    matches=[]
    for path in Path("/kaggle/input").rglob("config.json") if Path("/kaggle/input").exists() else []:
        try:
            cfg=json.loads(path.read_text(encoding="utf-8"))
            name="best.pt" if cfg.get("stage")=="development" else "final.pt"
            if cfg.get("model_name")=="small_cnn" and cfg.get("completed") and (path.parent/name).is_file():
                matches.append(path.parent)
        except (ValueError,OSError):
            continue
    if len(matches)!=1:
        raise ValueError(f"Tìm thấy {len(matches)} run. Đặt MODEL_RUN_DIR đúng thư mục config.json + trọng số của bạn")
    MODEL_RUN_DIR=matches[0]
model,config,checkpoint=load_competition_model(MODEL_RUN_DIR,device=DEVICE)
test_metadata=pd.read_csv(DATA_ROOT/"test.csv")
print("Model:",config["model_name"],"protocol:",config["protocol"]["version"],"epoch:",config["best_epoch"])
print("Device:",DEVICE,"EEG rows:",len(test_metadata))
''')
add("code",'''
OUT_DIR.mkdir(parents=True,exist_ok=True)
submission=create_competition_submission(model,test_metadata,DATA_ROOT/"test_spectrograms",
    OUT_DIR/"submission.csv",num_workers=NUM_WORKERS,batch_size=config["protocol"]["batch_size"])
report={"status":"submission_created_not_scored","rows":len(submission),
    "model":config["model_name"],"seed":config["seed"],"protocol_version":config["protocol"]["version"],
    "checkpoint_sha256":inference_file_hash(checkpoint),"device":DEVICE,
    "test_labels_available":False,"software_test_only":config.get("software_test_only",False)}
(OUT_DIR/"submission_info.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
display(submission.head())
display(report)
if report["software_test_only"]:
    print("SOFTWARE TEST ONLY: trọng số giả để kiểm thử, không dùng làm kết quả thực nghiệm hoặc nộp Kaggle")
else:
    print("Đã tạo submission.csv. Save Version rồi chọn Submit để Kaggle chấm điểm; chưa có điểm trong notebook này.")
''',"final-evaluation")
book={"cells":cells,"nbformat":4,"nbformat_minor":5,"metadata":{
    "kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":"3.11"}}}
output=ROOT/"notebooks/02_tien_kaggle_inference.ipynb"
output.write_text(json.dumps(book,ensure_ascii=False,indent=1)+"\n",encoding="utf-8",newline="\n")
print(output)
