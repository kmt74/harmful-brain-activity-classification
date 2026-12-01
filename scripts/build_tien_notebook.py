"""Create Tien's ready-to-run Kaggle notebook from the shared frozen pipeline."""
import json
from pathlib import Path
import runpy
import textwrap

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT/"scripts/build_shared_notebook.py"))
book = json.loads((ROOT/"notebooks/00_shared_hms_pipeline.ipynb").read_text(encoding="utf-8"))


def source(cell):
    return "".join(cell["source"])


def put(cell, value):
    cell["source"] = textwrap.dedent(value).strip().splitlines(True)


model_source = (ROOT/"src/hms_eeg/small_cnn.py").read_text(encoding="utf-8")
book["cells"][0]["source"] = textwrap.dedent('''
# Tiến — Small CNN trên spectrogram HMS

Notebook chạy độc lập trên Kaggle, không cần clone repo hoặc viết thêm model.
Đã có Small CNN 3 khối, split chung v3 nhúng sẵn, preprocessing/KL/train loop và phần đánh giá cuối.
Input `(B,4,100,300)` → Conv 16/32/64 + GroupNorm + ReLU + MaxPool → global average pooling → Linear → 6 logits.
Khởi tạo từ đầu, không pretrained, không resize hoặc softmax trong backbone.

**Cách chạy:** Import notebook này → Add Input competition HMS → chọn GPU → Save Version / Run All.
`RUN_TRAIN=True`, `RUN_FINAL=False`, `UNLOCK_TEST=False` đã đặt sẵn. Test vẫn khóa.
Giữ nguyên split và các tham số chung của nhóm. Chỉ đổi `RUN_TAG` nếu muốn một lần chạy mới.
Notebook báo lỗi rõ nếu chưa có GPU khi bật train để tránh vô tình chạy toàn bộ trên CPU.

**Đầu ra để bàn giao:** tải `tien_small_cnn_outputs.zip` ở Output; có checkpoint, cấu hình, log,
validation predictions, bảng metric, confusion matrix, learning curve và `TIEN_RUN_REPORT.md`.
Mỗi epoch lưu `last.pt` để resume; nếu bị ngắt giữa epoch, epoch đó chạy lại từ checkpoint epoch trước.
Giữ output của phiên cũ, Add Input output đó trong phiên mới rồi đặt `RESTORE_RUN_DIR` đúng thư mục có `last.pt`.
Không giảm epoch/tăng seed/chọn cấu hình bằng test. Final fit chỉ chạy sau khi nhóm chốt cấu hình.

**Dữ liệu:** audit ngày 30/11/2026 trên 106.800 mẫu, split train 85.405 / val 10.677 / test 10.718,
không giao nhau theo bệnh nhân. Mọi điểm model sẽ được tạo bởi lần chạy của bạn, chưa điền sẵn kết quả HMS.
''').strip().splitlines(True)

for cell in book["cells"]:
    text = source(cell)
    if cell["cell_type"] == "markdown" and "## 2. Phân công" in text:
        put(cell, '''
        ## 2. Model của Tiến

        | Khối | Chi tiết | Shape sau khối, bỏ chiều batch |
        |---|---|---|
        | Đầu vào chung | LL, RL, LP, RP; 100 bin tần số, 300 bin thời gian | 4 × 100 × 300 |
        | 1 | Conv 3×3, 4→16, GroupNorm(4), ReLU, MaxPool 2 | 16 × 50 × 150 |
        | 2 | Conv 3×3, 16→32, GroupNorm(4), ReLU, MaxPool 2 | 32 × 25 × 75 |
        | 3 | Conv 3×3, 32→64, GroupNorm(4), ReLU, MaxPool 2 | 64 × 12 × 37 |
        | Head | Global average pool → Linear(64,6) | 6 logits |

        Giữ AdamW, lr 3e-4, weight decay 1e-2, batch 16, tối đa 15 epoch, patience 4, seed 42,
        FP32, KL batchmean, không augmentation/class weighting. Worker chỉ tăng tốc đọc dữ liệu,
        không thay đổi input, loss hoặc phạm vi mẫu. Các thành viên khác có thể dùng cùng thiết lập I/O.
        ''')
    elif cell["cell_type"] == "markdown" and "## 3. Cách dùng" in text:
        put(cell, text.replace("5. Chạy các cell audit/loader/loss; triển khai `build_model` theo mục 10. Bật `RUN_TRAIN` khi sẵn sàng.",
            "5. Small CNN đã triển khai, `RUN_TRAIN=True`. Giữ nguyên cấu hình mặc định cho lần chạy chính thức đầu tiên."))
    elif "configuration" in cell.get("metadata",{}).get("tags",[]):
        text = text.replace("RUN_TRAIN = False", "RUN_TRAIN = True")
        text = text.replace('OUT_DIR = Path("/kaggle/working/hms_shared_outputs" if Path("/kaggle").exists() else "runs/hms_shared_outputs")',
            'OUT_DIR = Path("/kaggle/working/tien_small_cnn" if Path("/kaggle").exists() else "runs/tien_small_cnn")')
        text = text.replace('MODEL_NAME = "small_cnn"  # đổi theo người phụ trách','MODEL_NAME = "small_cnn"  # model của Tiến')
        put(cell, text + '''

REQUIRE_GPU = True
RESUME_TRAINING = True
RESTORE_RUN_DIR = None  # Path("/kaggle/input/<previous-output>/.../small_cnn_seed42_v1_development")
RUN_TAG = "v1"
NUM_WORKERS = min(2, os.cpu_count() or 1) if os.name != "nt" else 0
PROGRESS_EVERY = 200
''')
    elif cell["cell_type"] == "markdown" and "## 10. Hợp đồng backbone" in text:
        put(cell, '''
        ## 10. Small CNN và huấn luyện

        Model bên dưới đã hoàn chỉnh. Cell kiểm tra một batch thật qua forward/loss/backward trước khi train,
        rồi khởi tạo mới bằng seed chung. Train folds 2–9; validation fold 1; không tạo test loader.
        Chọn checkpoint theo KL validation thấp nhất; không so training KL với accuracy hoặc loss baseline khác.

        Sau mỗi epoch có best.pt, last.pt, config.json, history.csv; checkpoint tốt nhất kèm dự đoán validation.
        Resume kiểm tra model/seed/split/metadata/protocol, khôi phục optimizer và trạng thái RNG/loader.
        Khi run đã xong, chạy lại cùng thư mục chỉ nạp model tốt nhất; không train thêm ngoài ngân sách chung.
        Muốn làm lại độc lập, đổi RUN_TAG. Không ghi đè hoặc xóa run đã có.
        ''')
    elif cell["cell_type"] == "code" and "def build_model():" in text:
        put(cell, model_source + '\nMODEL_SOURCE_TEXT = ' + repr(model_source) + '\n\n' + '''
def build_model():
    return SmallCNN()

print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if RUN_TRAIN and REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("Bật GPU trong Kaggle Session options / Settings trước khi train")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed_everything(SEED)
probe = build_model().to(device)
probe_inputs = batch["inputs"][:2].to(device)
probe_targets = batch["target_probs"][:2].to(device)
probe_logits = probe(probe_inputs)
assert probe_logits.shape == (len(probe_inputs),6) and torch.isfinite(probe_logits).all()
probe_loss = kl_loss(probe_logits,probe_targets)
probe_loss.backward()
assert all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None)
model_spec = {"member":"Tiến","model":"small_cnn","channels":[16,32,64],"normalization":"GroupNorm(4)",
              "parameters":sum(p.numel() for p in probe.parameters()),"pretrained":False,
              "input_shape":[4,100,300],"output":"six logits","precision":"float32"}
(OUT_DIR/"model_spec.json").write_text(json.dumps(model_spec,indent=2,ensure_ascii=False),encoding="utf-8")
(OUT_DIR/"small_cnn.py").write_text(MODEL_SOURCE_TEXT,encoding="utf-8")
print("PASS: forward/loss/backward",model_spec)
del probe,probe_inputs,probe_targets,probe_logits,probe_loss
if torch.cuda.is_available():
    torch.cuda.empty_cache()

development_dir = OUT_DIR/f"{MODEL_NAME}_seed{SEED}_{RUN_TAG}_development"
if RUN_TRAIN:
    if DEMO_MODE:
        raise RuntimeError("Không train chính thức trên dữ liệu tổng hợp")
    if not (RUN_FULL_SIGNAL_AUDIT or SHARED_AUDIT_VALID):
        raise RuntimeError("Audit dữ liệu chưa khớp split chung")
    if RESTORE_RUN_DIR is not None:
        from shutil import copy2
        restore = Path(RESTORE_RUN_DIR)
        if not (restore/"last.pt").is_file():
            raise FileNotFoundError("RESTORE_RUN_DIR phải trỏ tới thư mục có last.pt")
        if not (development_dir/"last.pt").is_file():
            if development_dir.exists() and any(development_dir.iterdir()):
                raise FileExistsError("Thư mục đích chưa có checkpoint hợp lệ; đổi RUN_TAG hoặc kiểm tra run cũ")
            development_dir.mkdir(parents=True,exist_ok=True)
            for name in ("last.pt","best.pt","config.json","history.csv","predictions_val.csv","metrics_val.json"):
                if (restore/name).is_file():
                    copy2(restore/name,development_dir/name)
                    assert file_sha256(restore/name)==file_sha256(development_dir/name)
    model, development_config = train_common(build_model,frame,SPEC_DIR,development_dir,split_manifest,
        model_name=MODEL_NAME,seed=SEED,resume=RESUME_TRAINING,num_workers=NUM_WORKERS,
        progress_every=PROGRESS_EVERY)
    print("Best epoch:",development_config["best_epoch"])
else:
    print("Chỉ kiểm tra kỹ thuật một batch; chưa huấn luyện Small CNN")
''')
        cell["metadata"]["tags"] = ["tien-model-training"]
    elif cell["cell_type"] == "code" and "if RUN_FINAL:" in text and "train_common" in text:
        put(cell, text.replace('f"{MODEL_NAME}_seed{SEED}_final"', 'f"{MODEL_NAME}_seed{SEED}_{RUN_TAG}_final"').replace(
            'stage="final", final_epochs=FINAL_EPOCHS)',
            'stage="final", final_epochs=FINAL_EPOCHS,resume=RESUME_TRAINING,num_workers=NUM_WORKERS,progress_every=PROGRESS_EVERY)'))
    elif "final-evaluation" in cell.get("metadata",{}).get("tags",[]):
        put(cell, text + '''

if completed_reports:
    results_summary["member"] = "Tiến"
    results_summary.to_csv(OUT_DIR/"results_summary.csv",index=False)
    report_lines = ["# Kết quả Small CNN của Tiến", "", "Chạy trên split v3 của nhóm; test chỉ xuất khi đã được mở khóa.", ""]
    for result in completed_reports:
        report_lines.extend([f"## {result['stage']} / {result['split']}", "",
            f"Model: {result['model']}; seed {result['seed']}; epoch {result['best_epoch']}; {result['parameters']} tham số.",
            f"Số mẫu: {result['rows']}; bệnh nhân: {result['patients']}.",
            f"KL: {result['mean_kl']:.6f}; macro-F1: {result['macro_f1']:.6f}; balanced accuracy: {result['balanced_accuracy']:.6f}.",
            f"Split SHA-256: {result['split_sha256']}", ""])
    (OUT_DIR/"TIEN_RUN_REPORT.md").write_text("\\n".join(report_lines),encoding="utf-8")
    import zipfile
    archive_path = OUT_DIR/"tien_small_cnn_outputs.zip"
    with zipfile.ZipFile(archive_path,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT_DIR.rglob("*")):
            rel = path.relative_to(OUT_DIR)
            if path.is_file() and path.suffix!=".zip" and not {"synthetic_data","synthetic_split"}.intersection(rel.parts):
                archive.write(path,str(rel))
    print("TẢI VỀ ĐỂ BÀN GIAO:",archive_path)
else:
    print("Không tạo bộ kết quả train khi mới chạy kiểm tra kỹ thuật")
''')

out = ROOT/"notebooks/01_tien_small_cnn.ipynb"
out.write_text(json.dumps(book,ensure_ascii=False,indent=1)+"\n",encoding="utf-8",newline="\n")
print(out)
