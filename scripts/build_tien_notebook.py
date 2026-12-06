"""Create Tien's ready-to-run Kaggle notebook from the shared frozen pipeline."""
import json
from pathlib import Path
import runpy
import textwrap
import sys

if __name__ == "__main__" and "--legacy-v6" not in sys.argv:
    runpy.run_path(str(Path(__file__).resolve().parent/"build_competition_notebooks.py"), run_name="__main__")
    raise SystemExit(0)

ROOT = Path(__file__).resolve().parents[1]
runpy.run_path(str(ROOT/"scripts/build_shared_notebook.py"))
book = json.loads((ROOT/"notebooks/00_shared_hms_pipeline.ipynb").read_text(encoding="utf-8"))


def source(cell):
    return "".join(cell["source"])


def put(cell, value):
    cell["source"] = textwrap.dedent(value).strip().splitlines(True)


model_source = (ROOT/"src/hms_eeg/small_cnn.py").read_text(encoding="utf-8")
reload_source = (ROOT/"scripts/reload_tien_weights.py").read_text(encoding="utf-8")
book["cells"][0]["source"] = textwrap.dedent('''
# Tiến — Small CNN trên spectrogram HMS — split v6

Notebook chạy độc lập trên Kaggle, không cần clone repo hoặc viết thêm model.
**V6 90/5/5: train mới; giữ output v3/v4/v5 với notebook archive tương ứng, không resume checkpoint cũ trên split này.**
Đã có Small CNN 3 khối, split chung v6 nhúng sẵn, preprocessing/KL/train loop và phần đánh giá cuối.
Loss train phiên bản **v6-hybrid**: KL + 0,10 Hard CE + 0,05 Focal (gamma=2), hai hạng phụ chỉ khi ≥10 phiếu và q(consensus)≥0,8.
Soft CE chỉ để theo dõi; validation/early stopping dùng KL thuần. Đây là cấu hình thử nghiệm, chưa được chứng minh tốt hơn KL.
Input `(B,4,100,300)` → Conv 16/32/64 + GroupNorm + ReLU + MaxPool → global average pooling → Linear → 6 logits.
Khởi tạo từ đầu, không pretrained, không resize hoặc softmax trong backbone.

**Cách chạy:** Import notebook này → Add Input competition HMS → chọn GPU → Save Version / Run All.
`RUN_TRAIN=True`, `RUN_FINAL=False`, `UNLOCK_TEST=False` đã đặt sẵn. Test vẫn khóa.
Validation mỗi epoch; early stopping patience 4 theo KL validation; bàn giao `best.pt`, không dùng mặc định epoch cuối.
Giữ nguyên split và các tham số chung của nhóm. Chỉ đổi `RUN_TAG` nếu muốn một lần chạy mới.
Notebook báo lỗi rõ nếu chưa có GPU khi bật train để tránh vô tình chạy toàn bộ trên CPU.

**Đầu ra để bàn giao:** tải `tien_small_cnn_outputs.zip` ở Output; có checkpoint, cấu hình, log,
validation predictions, bảng metric, confusion matrix, learning curve và `TIEN_RUN_REPORT.md`.
Log lưu ở `run.log`, `events.jsonl`, `history.csv`; thông tin GPU/thư viện ở `config.json`.
Notebook nạp model mới từ `best.pt` và đối chiếu toàn bộ dự đoán validation trước khi bàn giao.
ZIP có checksum, code model, hướng dẫn nạp trọng số và bản split chung để kiểm tra lại.
Mỗi epoch lưu `last.pt` để resume; nếu bị ngắt giữa epoch, epoch đó chạy lại từ checkpoint epoch trước.
Giữ output của phiên cũ, Add Input output đó trong phiên mới rồi đặt `RESTORE_RUN_DIR` đúng thư mục có `last.pt`.
Không giảm epoch/tăng seed/chọn cấu hình bằng test. Final fit chỉ chạy sau khi nhóm chốt cấu hình.

**Dữ liệu:** audit ngày 03/12/2026 trên 106.800 mẫu, split train 85.440 / val 10.680 / test 10.680,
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
        FP32, hybrid KL/CE/Focal như notebook chung; validation KL batchmean, không augmentation/class weighting. Worker chỉ tăng tốc đọc dữ liệu,
        không thay đổi input, loss hoặc phạm vi mẫu. Các thành viên khác có thể dùng cùng thiết lập I/O.
        ''')
    elif cell["cell_type"] == "markdown" and "## 3. Cách dùng" in text:
        put(cell, text.replace("5. Chạy các cell audit/loader/loss; triển khai `build_model` theo mục 10. Bật `RUN_TRAIN` khi sẵn sàng.",
            "5. Small CNN đã triển khai, `RUN_TRAIN=True`. Giữ nguyên cấu hình mặc định cho lần chạy chính thức đầu tiên."))
    elif "configuration" in cell.get("metadata",{}).get("tags",[]):
        text = text.replace("RUN_TRAIN = False", "RUN_TRAIN = True")
        text = text.replace('OUT_DIR = Path("/kaggle/working/hms_shared_outputs_v6_hybrid" if Path("/kaggle").exists() else "runs/hms_shared_outputs_v6_hybrid")',
            'OUT_DIR = Path("/kaggle/working/tien_small_cnn_v6_hybrid" if Path("/kaggle").exists() else "runs/tien_small_cnn_v6_hybrid")')
        text = text.replace('MODEL_NAME = "small_cnn"  # đổi theo người phụ trách','MODEL_NAME = "small_cnn"  # model của Tiến')
        put(cell, text + '''

REQUIRE_GPU = True
RESUME_TRAINING = True
RESTORE_RUN_DIR = None  # Path("/kaggle/input/<previous-output>/.../small_cnn_seed42_v6_hybrid_development")
RELOAD_RUN_DIR = None  # RUN_TRAIN=False + Path tới run có best.pt để chỉ nạp/kiểm tra lại, không train
RUN_TAG = "v6_hybrid"
NUM_WORKERS = min(2, os.cpu_count() or 1) if os.name != "nt" else 0
PROGRESS_EVERY = 200
''')
    elif cell["cell_type"] == "markdown" and "## 10. Hợp đồng backbone" in text:
        put(cell, '''
        ## 10. Small CNN và huấn luyện

        Model bên dưới đã hoàn chỉnh. Khi `RUN_TRAIN=True`, cell kiểm tra một batch thật qua forward/loss/backward trước khi train,
        rồi khởi tạo mới bằng seed chung. Train folds 2–9; validation fold 1; không tạo test loader.
        Đặt `RUN_TRAIN=False`, giữ `RELOAD_RUN_DIR=None`, `RUN_FINAL=False` để chỉ kiểm tra dữ liệu/loss;
        chế độ này không tạo/chạy Small CNN, không tạo optimizer hay cập nhật trọng số.
        Chọn checkpoint theo KL validation thấp nhất; không so training KL với accuracy hoặc loss baseline khác.
        `train_kl` là trung bình online khi trọng số thay đổi; `val_kl` được đo ở cuối epoch. Không kết luận split sai
        chỉ từ chênh lệch này. Luôn dùng `best.pt` theo KL validation, không mặc định trọng số epoch cuối.

        Sau mỗi epoch có best.pt, last.pt, config.json, history.csv; checkpoint tốt nhất kèm dự đoán validation.
        run.log lưu stdout/stderr và traceback; events.jsonl lưu sự kiện/batch/epoch/resume;
        history.csv lưu KL train/val, F1/accuracy validation, learning rate, số mẫu, thời gian và bộ nhớ GPU.
        Resume kiểm tra model/seed/split/metadata/protocol, khôi phục optimizer và trạng thái RNG/loader.
        Khi run đã xong, chạy lại cùng thư mục chỉ nạp model tốt nhất; không train thêm ngoài ngân sách chung.
        Muốn làm lại độc lập, đổi RUN_TAG. Không ghi đè hoặc xóa run đã có.
        Chỉ nạp/đánh giá lại: RUN_TRAIN=False và RELOAD_RUN_DIR trỏ tới run cũ có best.pt.
        Không cần last.pt trong chế độ này; notebook kiểm tra checksum và so lại toàn bộ dự đoán validation.
        ''')
    elif cell["cell_type"] == "code" and "def build_model():" in text:
        put(cell, model_source + '\nMODEL_SOURCE_TEXT = ' + repr(model_source)
            + '\nRELOAD_SOURCE_TEXT = ' + repr(reload_source) + '\n\n' + '''
def build_model():
    return SmallCNN()

print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available())
if RUN_TRAIN and REQUIRE_GPU and not torch.cuda.is_available():
    raise RuntimeError("Bật GPU trong Kaggle Session options / Settings trước khi train")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed_everything(SEED)
model_spec = {"member":"Tiến","model":"small_cnn","channels":[16,32,64],"normalization":"GroupNorm(4)",
              "parameters":None,"expected_parameters":24230,"model_constructed":False,"pretrained":False,
              "input_shape":[4,100,300],"output":"six logits","precision":"float32"}
if RUN_TRAIN or RELOAD_RUN_DIR is not None:
    probe = build_model().to(device)
    model_spec.update(parameters=sum(p.numel() for p in probe.parameters()),model_constructed=True)
    if RUN_TRAIN:
        probe_inputs = batch["inputs"][:2].to(device)
        probe_targets = batch["target_probs"][:2].to(device)
        probe_logits = probe(probe_inputs)
        assert probe_logits.shape == (len(probe_inputs),6) and torch.isfinite(probe_logits).all()
        probe_loss = hybrid_loss_components(probe_logits,probe_targets,batch["consensus"][:2].to(device),
            batch["vote_count"][:2].to(device),config=PROTOCOL["loss"])["loss"] if isinstance(PROTOCOL["loss"],dict) else kl_loss(probe_logits,probe_targets)
        probe_loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in probe.parameters() if p.grad is not None)
        print("PASS: forward/loss/backward",model_spec)
        del probe_inputs,probe_targets,probe_logits,probe_loss
    del probe
else:
    print("CHECK ONLY: không tạo/chạy Small CNN hoặc optimizer; xem data_preflight.json")
(OUT_DIR/"model_spec.json").write_text(json.dumps(model_spec,indent=2,ensure_ascii=False),encoding="utf-8")
(OUT_DIR/"small_cnn.py").write_text(MODEL_SOURCE_TEXT,encoding="utf-8")
(OUT_DIR/"reload_weights.py").write_text(RELOAD_SOURCE_TEXT,encoding="utf-8")
(OUT_DIR/"preprocessing.json").write_text(json.dumps(PROTOCOL,indent=2),encoding="utf-8")
from shutil import copy2
reproducibility = OUT_DIR/"reproducibility"
reproducibility.mkdir(exist_ok=True)
for name in ("train_folds.csv","split_manifest.json"):
    copy2(SPLIT_DIR/name,reproducibility/name)
if torch.cuda.is_available():
    torch.cuda.empty_cache()

development_dir = OUT_DIR/f"{MODEL_NAME}_seed{SEED}_{RUN_TAG}_development"
def restore_development_run(source, require_last=True):
    source = Path(source)
    required = "last.pt" if require_last else "best.pt"
    if not (source/required).is_file():
        raise FileNotFoundError(f"Thư mục nguồn phải có {required}")
    saved_config = json.loads((source/"config.json").read_text(encoding="utf-8"))
    if saved_config["seed"] != SEED or saved_config["model_name"] != MODEL_NAME or saved_config["stage"] != "development":
        raise ValueError("Run nguồn khác seed/model/stage; giữ đúng cấu hình của run cần nạp")
    if (saved_config["protocol"] != PROTOCOL or saved_config["split_sha256"] != split_manifest["fold_sha256"]
            or saved_config["metadata_sha256"] != split_manifest["metadata_sha256"]):
        raise ValueError("Checkpoint khác protocol/split/metadata. V5 phải train mới; run v3/v4 dùng notebook archive v3/v4")
    if not (development_dir/required).is_file():
        if development_dir.exists() and any(development_dir.iterdir()):
            raise FileExistsError("Thư mục đích đang có dữ liệu; đổi RUN_TAG để giữ run cũ")
        development_dir.mkdir(parents=True,exist_ok=True)
        for name in ("last.pt","best.pt","config.json","history.csv","predictions_val.csv","metrics_val.json",
                     "run.log","events.jsonl","run_status.json","artifact_manifest.json","reload_verification.json"):
            if (source/name).is_file():
                copy2(source/name,development_dir/name)
                assert file_sha256(source/name)==file_sha256(development_dir/name)

if RUN_TRAIN and RELOAD_RUN_DIR is not None:
    raise ValueError("Đặt RUN_TRAIN=False khi chỉ muốn nạp trọng số qua RELOAD_RUN_DIR")
if RUN_TRAIN:
    if DEMO_MODE:
        raise RuntimeError("Không train chính thức trên dữ liệu tổng hợp")
    if not (RUN_FULL_SIGNAL_AUDIT or SHARED_AUDIT_VALID):
        raise RuntimeError("Audit dữ liệu chưa khớp split chung")
    if RESTORE_RUN_DIR is not None:
        restore_development_run(RESTORE_RUN_DIR)
    model, development_config = train_common(build_model,frame,SPEC_DIR,development_dir,split_manifest,
        model_name=MODEL_NAME,seed=SEED,resume=RESUME_TRAINING,num_workers=NUM_WORKERS,
        progress_every=PROGRESS_EVERY)
    print("Best epoch:",development_config["best_epoch"])
elif RELOAD_RUN_DIR is not None:
    restore_development_run(RELOAD_RUN_DIR,require_last=False)
else:
    print("Chỉ kiểm tra dữ liệu/loss; không chạy Small CNN, không huấn luyện")

if RUN_TRAIN or RELOAD_RUN_DIR is not None:
    model, development_config, reload_check = verify_validation_reload(
        build_model,frame,SPEC_DIR,development_dir,device=device,num_workers=NUM_WORKERS)
    print("PASS: nạp lại best.pt và đối chiếu toàn bộ validation",reload_check)
''')
        cell["metadata"]["tags"] = ["tien-model-training"]
    elif cell["cell_type"] == "code" and "if RUN_FINAL:" in text and "train_common" in text:
        put(cell, text.replace('f"{MODEL_NAME}_seed{SEED}_final"', 'f"{MODEL_NAME}_seed{SEED}_{RUN_TAG}_final"').replace(
            'stage="final", final_epochs=FINAL_EPOCHS)',
            'stage="final", final_epochs=FINAL_EPOCHS,resume=RESUME_TRAINING,num_workers=NUM_WORKERS,progress_every=PROGRESS_EVERY)'))
    elif "final-evaluation" in cell.get("metadata",{}).get("tags",[]):
        text = text.replace("if RUN_TRAIN:", "if RUN_TRAIN or RELOAD_RUN_DIR is not None:")
        put(cell, text + '''

if completed_reports:
    results_summary["member"] = "Tiến"
    results_summary.to_csv(OUT_DIR/"results_summary.csv",index=False)
    report_lines = ["# Kết quả Small CNN của Tiến", "", "Chạy trên split v6 của nhóm; test chỉ xuất khi đã được mở khóa.", ""]
    for result in completed_reports:
        report_lines.extend([f"## {result['stage']} / {result['split']}", "",
            f"Model: {result['model']}; seed {result['seed']}; epoch {result['best_epoch']}; {result['parameters']} tham số.",
            f"Số mẫu: {result['rows']}; bệnh nhân: {result['patients']}.",
            f"KL: {result['mean_kl']:.6f}; macro-F1: {result['macro_f1']:.6f}; balanced accuracy: {result['balanced_accuracy']:.6f}.",
            f"Split SHA-256: {result['split_sha256']}", ""])
    (OUT_DIR/"TIEN_RUN_REPORT.md").write_text("\\n".join(report_lines),encoding="utf-8")
    (OUT_DIR/"RELOAD_INSTRUCTIONS.md").write_text(
        "# Nạp lại Small CNN\\n\\n"
        "Tiếp tục train: Add Input output cũ, RESTORE_RUN_DIR trỏ tới run có last.pt, RUN_TRAIN=True.\\n"
        "Chỉ đánh giá lại: RUN_TRAIN=False, RELOAD_RUN_DIR trỏ tới run có best.pt/config/history/predictions_val.\\n"
        "Giữ cùng split, seed, model, preprocessing; test vẫn khóa.\\n\\n"
        "Sau giải nén, nạp model độc lập bằng: python reload_weights.py --run-dir small_cnn_seed42_v6_hybrid_development\\n"
        "Thêm --tensor inputs.pt --output probs.csv để dự đoán Tensor float32 (B,4,100,300) đã qua preprocessing chung.\\n"
        "Với Parquet HMS thô, dùng notebook để giữ đúng offset/mask/log1p/quantile/Z-score.\\n"
        "best.pt = trọng số checkpoint validation tốt nhất; last.pt = trạng thái tiếp tục train (optimizer/RNG/epoch/best).\\n"
        "history.csv = metric từng epoch; run.log = console/errors; events.jsonl = timeline; config.json = GPU/thư viện/protocol.\\n"
        "reload_verification.json xác nhận nạp best.pt cho dự đoán validation khớp; artifact_manifest.json và bundle_manifest.json ghi SHA-256.\\n",
        encoding="utf-8")
    import zipfile
    archive_path = OUT_DIR/"tien_small_cnn_outputs.zip"
    def deliverable_files():
        return [p for p in sorted(OUT_DIR.rglob("*")) if p.is_file()
            and p.suffix not in {".zip",".sha256",".tmp"} and p.name!="bundle_manifest.json"
            and not {"synthetic_data","synthetic_split"}.intersection(p.relative_to(OUT_DIR).parts)]
    atomic_json(OUT_DIR/"bundle_manifest.json", {"schema":1,"synthetic":DEMO_MODE,
        "files":{p.relative_to(OUT_DIR).as_posix():{"sha256":file_sha256(p),"bytes":p.stat().st_size}
                 for p in deliverable_files()}})
    with zipfile.ZipFile(archive_path,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for path in deliverable_files()+[OUT_DIR/"bundle_manifest.json"]:
            archive.write(path,path.relative_to(OUT_DIR).as_posix())
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None,"ZIP bị lỗi CRC"
    (OUT_DIR/"tien_small_cnn_outputs.zip.sha256").write_text(file_sha256(archive_path)+"  "+archive_path.name+"\\n",encoding="utf-8")
    print("TẢI VỀ ĐỂ BÀN GIAO:",archive_path)
else:
    print("Không tạo bộ kết quả train khi mới chạy kiểm tra kỹ thuật")
''')

release = {r["split"]: r for r in __import__("csv").DictReader((ROOT/"artifacts/hms_shared_split_v6_hybrid/split_audit.csv").open(encoding="utf-8"))}
summary_text = "split train " + f"{int(release['train']['rows']):,}".replace(",", ".") + " / val " + f"{int(release['val']['rows']):,}".replace(",", ".") + " / test " + f"{int(release['test']['rows']):,}".replace(",", ".")
for cell in book["cells"]:
    if cell["cell_type"] == "markdown":
        text = source(cell).replace("split train 85.440 / val 10.680 / test 10.680", summary_text)
        cell["source"] = text.splitlines(True)
out = ROOT/"notebooks/01_tien_small_cnn.ipynb"
out.write_text(json.dumps(book,ensure_ascii=False,indent=1)+"\n",encoding="utf-8",newline="\n")
print(out)
