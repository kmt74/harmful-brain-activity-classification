"""Build standalone v7 notebooks: check/develop/full_train/submit, no execution."""
import ast
import base64
import json
from pathlib import Path
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/hms_competition_v7"
MEMBERS = [
    ("01_tien_small_cnn.ipynb", "Tiến", "small_cnn"),
    ("02_nhuong_resnet18.ipynb", "Nhương", "resnet18"),
    ("03_thao_efficientnet_b0.ipynb", "Thảo", "efficientnet_b0"),
    ("04_manh_efficientnetv2_b3.ipynb", "Mạnh", "tf_efficientnetv2_b3"),
    ("05_kien_convnext_tiny.ipynb", "Kiên", "convnext_tiny"),
    ("06_tien_efficientnet_b2.ipynb", "Tiến — thử thêm", "efficientnet_b2"),
]
MODULES = ("constants", "targets", "evaluation", "spectrogram_dataset", "split_design", "split_design_v5",
           "split_design_v6", "losses", "competition_support", "shared_protocol")


def inline(name):
    source = (ROOT / "src/hms_eeg" / f"{name}.py").read_text(encoding="utf-8")
    removed = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom) and (node.level or node.module == "__future__"):
            removed.update(range(node.lineno, node.end_lineno + 1))
    return "\n".join(line for i, line in enumerate(source.splitlines(), 1) if i not in removed)


def cell(kind, text, tag=None):
    result = {"cell_type": kind, "metadata": {"tags": [tag]} if tag else {},
              "source": textwrap.dedent(text).strip().splitlines(True)}
    if kind == "code": result.update(outputs=[], execution_count=None)
    return result


WORKFLOW = '''
def locate_root(needs_test=False):
    if DATA_ROOT is not None:
        return Path(DATA_ROOT)
    name = "test.csv" if needs_test else "train.csv"
    directory = "test_spectrograms" if needs_test else "train_spectrograms"
    roots = [p.parent for p in Path("/kaggle/input").rglob(name) if (p.parent/directory).is_dir()]
    local = Path("D:/Datasets/hms-harmful-brain-activity-classification")
    if not roots and (local/name).is_file(): roots = [local]
    if len(roots) != 1: raise ValueError("Đặt DATA_ROOT rõ ràng khi thiếu hoặc có nhiều bản HMS")
    return roots[0]

def find_run(stage, explicit=None, completed=True):
    if explicit is not None: return Path(explicit)
    found = []
    for base in (Path("/kaggle/input"), OUT_DIR):
        if not base.exists(): continue
        for p in base.rglob("config.json"):
            try: c=json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError): continue
            if (c.get("stage")==stage and c.get("model_name")==MODEL_NAME
                and c.get("protocol",{}).get("version","").startswith("hms-competition-v7")
                and (not completed or c.get("completed"))): found.append(p.parent)
    found = list(dict.fromkeys(p.resolve() for p in found))
    if len(found)!=1: raise ValueError(f"Cần đúng một run {stage} phù hợp; tìm thấy {len(found)}. Gắn output cũ và đặt đường dẫn rõ ràng.")
    return found[0]

def restore_stage(source, target, stage):
    from shutil import copytree
    source, target = Path(source).resolve(), Path(target).resolve()
    if not target.is_relative_to(OUT_DIR.resolve()): raise ValueError("Restore outside output directory")
    c=json.loads((source/"config.json").read_text(encoding="utf-8"))
    if c["stage"]!=stage or c["model_name"]!=MODEL_NAME or c["protocol"]!=PROTOCOL:
        raise ValueError("Restore stage/model/recipe mismatch; keep source settings")
    if c["split_sha256"]!=run_manifest["fold_sha256"] or c["metadata_sha256"]!=run_manifest["metadata_sha256"]:
        raise ValueError("Restore data mismatch")
    if source==target: return
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Working run already exists; do not overwrite newer checkpoints with old input")
    copytree(source,target)

def write_runtime_assets():
    (OUT_DIR/"runtime_pipeline.py").write_text(RUNTIME_SOURCE,encoding="utf-8")
    (OUT_DIR/"recipe.json").write_text(json.dumps(PROTOCOL,indent=2),encoding="utf-8")
    (OUT_DIR/"HOW_TO_RUN.txt").write_text(
        "1 develop: patient validation, choose best epoch.\\n"
        "2 full_train: Add Input develop output; fresh model, all labeled rows, fixed selected epoch count.\\n"
        "3 submit: Add Input full output; Internet OFF; full weights only, inference creates /kaggle/working/submission.csv.\\n"
        "Validation metrics belong to development. A model trained on all rows has no held-out internal validation score.\\n",
        encoding="utf-8")

if MODE not in {"check","develop","full_train","submit"}: raise ValueError("Unknown MODE")
OUT_DIR.mkdir(parents=True,exist_ok=True)
if MODE=="submit":
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TRANSFORMERS_OFFLINE"]="1"
    if OFFLINE_WHEEL_DIR is not None:
        import subprocess
        wheels=sorted(Path(OFFLINE_WHEEL_DIR).glob("timm-*.whl"))
        if len(wheels)!=1: raise ValueError("Expected one pinned timm wheel")
        subprocess.run([sys.executable,"-m","pip","install","--no-index","--no-deps",str(wheels[0])],check=True)
    root=locate_root(needs_test=True)
    test_metadata=pd.read_csv(root/"test.csv")
    if not {"eeg_id","spectrogram_id"}.issubset(test_metadata): raise ValueError("Invalid competition test.csv")
    paths=list(FULL_RUN_DIRS) if FULL_RUN_DIRS else [find_run("final")]
    if REQUIRE_GPU and not torch.cuda.is_available(): raise RuntimeError("Bật GPU cho inference của các backbone lớn")
    result=submit_full_runs(paths,test_metadata,root/"test_spectrograms",SUBMISSION_PATH,
        device="cuda" if torch.cuda.is_available() else "cpu",num_workers=NUM_WORKERS,weights=ENSEMBLE_WEIGHTS)
    if (root/"sample_submission.csv").is_file():
        template=pd.read_csv(root/"sample_submission.csv")
        if set(template.eeg_id)==set(test_metadata.eeg_id) and len(template)==len(test_metadata):
            result=check_submission(result,template.eeg_id.to_numpy())
            result.to_csv(SUBMISSION_PATH,index=False)
        else:
            print("Sample submission vẫn là ví dụ công khai; giữ toàn bộ EEG IDs từ test.csv hiện tại.")
    from shutil import copy2
    if Path(SUBMISSION_PATH).resolve()!=(OUT_DIR/"submission.csv").resolve(): copy2(SUBMISSION_PATH,OUT_DIR/"submission.csv")
    evidence_path=Path(SUBMISSION_PATH).parent/"submission_manifest.json"
    evidence=json.loads(evidence_path.read_text(encoding="utf-8"))
    evidence.update(submission_sha256=file_sha256(SUBMISSION_PATH),columns=list(result.columns))
    atomic_json(evidence_path,evidence)
    if evidence_path.resolve()!=(OUT_DIR/"submission_manifest.json").resolve(): copy2(evidence_path,OUT_DIR/"submission_manifest.json")
    print("SUBMISSION:",SUBMISSION_PATH,"rows:",len(result))
    if len(result)==1: print("Đây là test ví dụ công khai; Kaggle thay test khi chấm. Chưa có điểm hoặc nhãn test trong notebook.")
    display(result.head())
else:
    root=locate_root(); SPEC_DIR=root/"train_spectrograms"
    metadata=pd.read_csv(root/"train.csv")
    restore_official_split(SPLIT_DIR,OFFICIAL_MAPPING_ZLIB,OFFICIAL_MANIFEST,OFFICIAL_SHA256)
    frame,split_manifest=freeze_or_load_split(metadata,SPLIT_DIR,expected_sha256=OFFICIAL_SHA256)
    # Pin data first; any recipe ablation gets its own saved per-run protocol/hash.
    PROTOCOL["amp"]=bool(USE_AMP)
    PROTOCOL["seed"]=SEED
    PROTOCOL["augmentation"]["enabled"]=bool(USE_MASKING)
    PROTOCOL["representation"]=REPRESENTATION
    PROTOCOL["input_shape"][0]=8 if REPRESENTATION=="full_plus_center" else 4
    PROTOCOL["pretrained"]=bool(USE_PRETRAINED and MODEL_NAME!="small_cnn")
    PROTOCOL["preprocess"]="v7:"+REPRESENTATION+";independent-log1p-q995-zscore"
    if LOSS_MODE=="kl":
        PROTOCOL["loss"]=LEGACY_PROTOCOL_V5["loss"]
        PROTOCOL["version"]="hms-competition-v7-kl-full-fit"
    elif LOSS_MODE!="hybrid": raise ValueError("LOSS_MODE must be hybrid or kl")
    run_manifest={**split_manifest,"protocol":copy.deepcopy(PROTOCOL),"protocol_sha256":json_hash(PROTOCOL),
                  "source_split_protocol_sha256":split_manifest["protocol_sha256"]}
    write_runtime_assets()
    audit=split_audit(frame); audit.to_csv(OUT_DIR/"development_data_audit.csv",index=False)
    display(audit)
    train_part,val_part=stage_rows(frame,"development")
    assert set(train_part.patient_id).isdisjoint(val_part.patient_id)
    assert len(train_part)+len(val_part)==len(frame)
    for key in ("patient_id","eeg_id","spectrogram_id"):
        assert frame.groupby(key).split.nunique().eq(1).all(),key
    print("Development:",len(train_part),"train /",len(val_part),"validation. Full fit:",len(frame),"labeled rows.")
    # Bounded real-window/loss checks. No backbone is created here.
    checks=[]
    for role,part in (("train",train_part),("val",val_part)):
        sample=part.sample(n=min(16,len(part)),random_state=SEED)
        ds=V7SpectrogramDataset(sample,SPEC_DIR,protocol=PROTOCOL,training=False)
        for i in range(len(ds)):
            item=ds[i];row=sample.iloc[i]
            assert int(item["label_id"])==int(row.label_id)
            assert tuple(item["inputs"].shape)==tuple(PROTOCOL["input_shape"])
            assert torch.isfinite(item["inputs"]).all()
            np.testing.assert_allclose(item["target_probs"].numpy(),normalized_votes(sample.iloc[[i]])[0],atol=1e-7)
            assert int(item["vote_count"])==int(row[list(VOTE_COLUMNS)].sum())
            checks.append({"role":role,"label_id":int(row.label_id),"finite":True})
    pd.DataFrame(checks).to_csv(OUT_DIR/"data_preflight_windows.csv",index=False)
    atomic_json(OUT_DIR/"data_preflight.json",{"status":"PASS","checked_windows":len(checks),
        "development_patient_overlap":0,"full_fit_rows":len(frame),"model_executed":False})
    prior=normalized_votes(train_part).mean(0)
    prior_p=pd.DataFrame(np.tile(prior,(len(val_part),1)),columns=VOTE_COLUMNS)
    prior_p.insert(0,"label_id",val_part.label_id.to_numpy())
    atomic_json(OUT_DIR/"prior_validation_metrics.json",evaluate_predictions(val_part,prior_p))
    print("Recipe:",json.dumps(PROTOCOL,indent=2))
    if MODE=="check": print("CHECK ONLY: no model/optimizer/forward/backward/training/submission.")
    elif MODE=="develop":
        if REQUIRE_GPU and not torch.cuda.is_available(): raise RuntimeError("Bật GPU trước khi train")
        run=OUT_DIR/f"{MODEL_NAME}_seed{SEED}_v7_development"
        if RESTORE_RUN_DIR is not None: restore_stage(RESTORE_RUN_DIR,run,"development")
        factory=lambda:build_competition_model(MODEL_NAME,PROTOCOL,pretrained=USE_PRETRAINED and not (run/"last.pt").exists())
        model,development_config=train_common(factory,frame,SPEC_DIR,run,run_manifest,
            model_name=MODEL_NAME,seed=SEED,resume=True,num_workers=NUM_WORKERS,progress_every=200)
        del model
        fresh=lambda:build_competition_model(MODEL_NAME,PROTOCOL,pretrained=False)
        model,development_config,reload_check=verify_validation_reload(fresh,frame,SPEC_DIR,run,
            device="cuda" if torch.cuda.is_available() else "cpu",num_workers=NUM_WORKERS)
        summary=export_run_evaluation(frame,run)
        atomic_json(OUT_DIR/"full_training_plan.json",{"development_run":str(run),"model":MODEL_NAME,
            "selected_epochs":development_config["best_epoch"],"full_training_rows":len(frame),
            "development_val_kl":summary["mean_kl"],"protocol_sha256":run_manifest["protocol_sha256"],
            "next_mode":"full_train","initialize_fresh":True})
        display(pd.DataFrame([summary]));print("NEXT: save output, Add Input vào phiên mới, MODE=full_train.")
    elif MODE=="full_train":
        if REQUIRE_GPU and not torch.cuda.is_available(): raise RuntimeError("Bật GPU trước khi train")
        source=find_run("development",DEVELOPMENT_RUN_DIR)
        selected=json.loads((source/"config.json").read_text(encoding="utf-8"))
        if not selected["completed"] or selected["stage"]!="development" or selected["model_name"]!=MODEL_NAME:
            raise ValueError("Select a completed development run for this member")
        if (selected["protocol"]!=PROTOCOL or selected["split_sha256"]!=run_manifest["fold_sha256"]
            or selected["metadata_sha256"]!=run_manifest["metadata_sha256"]):
            raise ValueError("Keep exactly the recipe selected in development")
        epochs=int(selected["best_epoch"]) if FULL_EPOCHS is None else int(FULL_EPOCHS)
        if FULL_EPOCHS is not None and FULL_EPOCHS!=epochs: raise ValueError("FULL_EPOCHS must be an integer")
        if epochs<1 or epochs>PROTOCOL["epochs"]: raise ValueError("Fix full epochs from validation within the declared budget")
        run=OUT_DIR/f"{MODEL_NAME}_seed{SEED}_v7_full_all_labeled"
        if RESTORE_RUN_DIR is not None: restore_stage(RESTORE_RUN_DIR,run,"final")
        factory=lambda:build_competition_model(MODEL_NAME,PROTOCOL,pretrained=USE_PRETRAINED and not (run/"last.pt").exists())
        model,full_config=train_common(factory,frame,SPEC_DIR,run,run_manifest,model_name=MODEL_NAME,
            seed=SEED,stage="final",final_epochs=epochs,resume=True,num_workers=NUM_WORKERS,progress_every=200)
        assert full_config["train_rows"]==len(frame) and full_config["validation_rows"]==0
        atomic_json(run/"development_selection.json",{"source_config_sha256":file_sha256(source/"config.json"),
            "selected_epochs":epochs,"development_best_epoch":selected["best_epoch"],"initialization":"fresh, not dev weights",
            "validation_metrics_are_from_development_not_full_model":True})
        write_artifact_manifest(run)
        atomic_json(OUT_DIR/"full_fit_summary.json",{"model":MODEL_NAME,"trained_rows":len(frame),
            "epochs":epochs,"weights":str(run/"final.pt"),"held_out_internal_test":False,
            "independent_full_fit_validation_score":None,"next_mode":"submit"})
        print("FULL FIT COMPLETE:",len(frame),"rows. NEXT: Add Input full output, MODE=submit, Internet OFF.")
'''


FINAL_CELL = '''
workflow={"mode":MODE,"member":MEMBER,"model":MODEL_NAME,"training_run_here":MODE in {"develop","full_train"},
    "submission_created":MODE=="submit","test_labels_used":False,
    "note":"Full-fit model has no independent validation score; keep development metrics separate."}
atomic_json(OUT_DIR/"workflow_status.json",workflow)
if MODE=="develop":
    display(pd.read_csv(run/"evaluation/per_class.csv"))
    from IPython.display import Image,display
    display(Image(filename=str(run/"evaluation/learning_curve.png")))
    display(Image(filename=str(run/"evaluation/confusion_matrix.png")))
if MODE in {"develop","full_train"} and EXPORT_TIMM_WHEEL and MODEL_NAME!="small_cnn":
    import subprocess,importlib.metadata
    wheels=OUT_DIR/"wheels";wheels.mkdir(exist_ok=True)
    subprocess.run([sys.executable,"-m","pip","download","--no-deps","--dest",str(wheels),
                    "timm=="+importlib.metadata.version("timm")],check=True)
if MODE!="check" and PACK_OUTPUT:
    import zipfile
    archive=OUT_DIR/f"{MODEL_NAME}_v7_{MODE}_outputs.zip"
    files=[p for p in sorted(OUT_DIR.rglob("*")) if p.is_file() and p.suffix not in {".zip",".tmp",".sha256"}
           and p.name!="bundle_manifest.json"]
    atomic_json(OUT_DIR/"bundle_manifest.json",{"files":{p.relative_to(OUT_DIR).as_posix():
        {"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in files}})
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in files+[OUT_DIR/"bundle_manifest.json"]:z.write(p,p.relative_to(OUT_DIR).as_posix())
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    archive.with_suffix(".zip.sha256").write_text(file_sha256(archive)+"  "+archive.name+"\\n",encoding="utf-8")
    print("TẢI OUTPUT:",archive)
display(workflow)
'''


def build(filename, member, model, *, template=False):
    manifest = json.loads((BUNDLE / "split_manifest.json").read_text(encoding="utf-8"))
    mapping = base64.b64encode(zlib.compress((BUNDLE / "train_folds.csv").read_bytes(), 9)).decode()
    runtime = "\n\n".join(inline(name) for name in MODULES)
    cells = [cell("markdown", f'''
    # HMS v7 — {member} — {model}: validation → full data → submission

    **Kế hoạch mới:** development dùng ~90% train / ~10% validation theo bệnh nhân; không giữ test nội bộ.
    Sau khi chốt epoch bằng validation, model mới được train trên **toàn bộ 106.800 dòng train.csv**.
    Test ẩn Kaggle chỉ dùng suy luận, không có nhãn trong notebook. Không train 100% rồi gọi điểm trên val cũ là đánh giá độc lập.

    ## Ba phiên Kaggle
    1. `MODE="develop"`: Add Input HMS, bật GPU; validation mỗi epoch, KL thấp nhất, early stopping patience 4.
    2. `MODE="full_train"`: Add Input output development, giữ recipe, tự lấy best_epoch; **khởi tạo mới** và train mọi dòng có nhãn.
    3. `MODE="submit"`: Add Input output full_train, **tắt Internet**, chỉ nạp final.pt rồi tạo `/kaggle/working/submission.csv`.
       Save Version, chọn output submission.csv để Submit/Late Submission nếu tài khoản còn quyền. Notebook không tự nộp bài.

    Đây là code competition, phiên chấm có giới hạn 9 giờ; không gộp việc train hai giai đoạn vào phiên submit.
    Chạy public test một dòng chỉ kiểm tra xuất file; Kaggle thay test khi chấm. Không có điểm/nhãn test được bịa sẵn.

    Bản này tham khảo các giải pháp HMS mạnh; không phải tái lập trọn vẹn SOTA hoặc bảo đảm điểm của tác giả.
    Chưa train model v7 tại máy điều phối. Bản cũ được giữ trong notebooks/archive.
    ''')]
    config = f'''
    from pathlib import Path
    import os,json,sys
    MODE = {"'check'" if template else "'develop'"}
    MEMBER = {member!r}
    MODEL_NAME = {model!r}
    DATA_ROOT = None
    OUT_DIR = Path("/kaggle/working/hms_v7_"+MODEL_NAME if Path("/kaggle").exists() else "runs/hms_v7_"+MODEL_NAME)
    SPLIT_DIR = OUT_DIR/"development_split"
    SUBMISSION_PATH = Path("/kaggle/working/submission.csv") if Path("/kaggle").exists() else OUT_DIR/"submission.csv"
    DEVELOPMENT_RUN_DIR = None  # Path tới run development có config.json/best.pt; tự tìm nếu đúng một run phù hợp
    RESTORE_RUN_DIR = None  # Chỉ resume đúng stage/recipe/checksum; không nạp dev weights sang full fit
    FULL_RUN_DIRS = []  # MODE submit: một thư mục full fit; nhiều thư mục để ensemble trung bình xác suất
    ENSEMBLE_WEIGHTS = None  # None = bằng nhau; không chọn trọng số theo điểm test
    FULL_EPOCHS = None  # None = best_epoch từ development
    LOSS_MODE = "hybrid"  # giữ cấu hình đã thống nhất; "kl" là ablation riêng, không trộn checkpoint
    REPRESENTATION = "full_plus_center"  # 8 kênh; "full" = 4 kênh, là recipe khác
    USE_PRETRAINED = {model != 'small_cnn'}  # ImageNet cho timm; Small CNN là baseline khởi tạo ngẫu nhiên
    USE_MASKING = True
    USE_AMP = True
    REQUIRE_GPU = True
    SEED = 42
    NUM_WORKERS = min(2,os.cpu_count() or 1) if os.name!="nt" else 0
    PACK_OUTPUT = True
    EXPORT_TIMM_WHEEL = False  # phiên train có Internet: True để lưu wheel timm chính xác, không lấy dependencies
    OFFLINE_WHEEL_DIR = None  # MODE submit nếu cần cài timm từ wheel đã gắn; không tải Internet
    '''
    cells += [cell("code", config, "configuration"), cell("markdown", '''
    ## Pipeline chung và các phần tham khảo giải pháp mạnh
    - Giữ nhãn mềm và KL validation; hybrid cũ vẫn là lựa chọn thử nghiệm, chưa chứng minh tốt hơn KL thuần.
    - Full 600 giây + vùng trung tâm ~50 giây chuẩn hóa riêng, ghép thành 8 kênh. Đây là hai góc nhìn của Kaggle spectrogram,
      không phải đã dùng thêm EEG thô. Không tải HMS pretrained đã nhìn thấy bệnh nhân validation.
    - Time/frequency masking chỉ trên train, không thay nhãn; không augment validation/test.
    - Pretrained ImageNet cho backbone hỗ trợ, AMP CUDA + GradScaler, AdamW và cosine LR; Small CNN là baseline riêng.
    - Có export, checkpoint/resume RNG/optimizer/scaler/scheduler, kiểm lại dự đoán validation sau reload.
    - `FULL_RUN_DIRS` có thể nhận nhiều full model để ensemble xác suất; các model phải được chốt trước khi xem điểm test.

    Nguồn: [HMS rules/evaluation](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/overview),
    [15th-place code](https://github.com/brendanartley/HMS-Competition),
    [4th-place public code](https://github.com/bilzard/kaggle-hms-public),
    [timm model API](https://huggingface.co/docs/timm/reference/models),
    [SpecAugment](https://arxiv.org/abs/1904.08779).
    DINOv2/EEG-Transformer/Mamba 2026 dùng đầu vào và tập dữ liệu khác, chưa tích hợp như thể đã tái lập.
    '''), cell("code", runtime + "\nuse_protocol_v7()", "runtime")]
    cells += [cell("code", "OFFICIAL_SHA256 = " + repr(manifest["fold_sha256"]) + "\nOFFICIAL_MANIFEST = " + repr(manifest)
        + "\nOFFICIAL_MAPPING_ZLIB = " + repr(mapping) + "\nRUNTIME_SOURCE = " + repr(runtime), "official-split")]
    cells += [cell("markdown", '''
    ## Chạy chế độ đã chọn
    `check` chỉ đọc metadata và 32 cửa sổ train/validation, không tạo model. `develop` chưa dùng mọi dòng để fit vì cần val.
    `full_train` dùng đủ 100% dữ liệu có nhãn, không early stop trên val đã đưa vào train. `submit` không đọc train.csv.

    Timm cần sẵn trên Kaggle cho các backbone tương ứng. Phiên train có thể tải ImageNet weights;
    phiên submit dùng `pretrained=False` và final.pt đã gắn, nên không tải weights.
    Nếu thiếu timm offline, gắn wheel đúng phiên bản và đặt OFFLINE_WHEEL_DIR; dependencies torch/torchvision phải tương thích.
    Không lấy accuracy/F1 từ test ẩn; đánh giá chi tiết dùng CSV validation của development.
    '''), cell("code", WORKFLOW, "workflow"), cell("markdown", '''
    ## Đánh giá cuối và bàn giao
    Development: KL, macro-F1, accuracy, balanced accuracy, metric từng lớp, confusion matrix, learning curve và reload check.
    Full fit: số dòng thực sự train, epoch và final weights; **không có điểm validation độc lập cho model đã học toàn bộ**.
    Submit: schema/ID/xác suất và nguồn checkpoint; điểm Kaggle chỉ có sau khi nền tảng chấm.
    Giữ config/history/log, best.pt/last.pt/final.pt, SHA256 và version notebook để nhóm tổng hợp.
    '''), cell("code", FINAL_CELL, "final-evaluation")]
    for i, c in enumerate(cells):
        c["id"] = f"v7-{i:03d}"
        if c["cell_type"] == "code": compile("".join(c["source"]), filename, "exec")
    book = {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"}}}
    path = ROOT / "notebooks" / filename
    path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(path)


if __name__ == "__main__":
    build("00_shared_hms_pipeline.ipynb", "Mẫu chung — chọn MODEL_NAME", "small_cnn", template=True)
    for filename, member, model in MEMBERS: build(filename, member, model)
    # Keep the previous B2 download URL current; exact same notebook as the new 06 entry.
    (ROOT/"notebooks/03_tien_efficientnet_b2.ipynb").write_bytes((ROOT/"notebooks/06_tien_efficientnet_b2.ipynb").read_bytes())
