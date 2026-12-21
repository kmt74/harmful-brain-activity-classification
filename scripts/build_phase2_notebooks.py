"""Generate readable, standalone Kaggle notebooks; never execute/train a model."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import textwrap

sys.path.insert(0,str(Path(__file__).resolve().parent))
from build_competition_notebooks import cell, inline, compressed_text, verify_source_budget, split_code

ROOT=Path(__file__).resolve().parents[1]
MODULES=("constants","targets","evaluation","spectrogram_dataset","split_design","split_design_v5",
    "split_design_v6","losses","phase2_cv","phase2_data","phase2_models","competition_support","shared_protocol","phase2_support")
BOOKS=[
    ("00_shared_hms_phase2.ipynb","b3_kl_control","Cả nhóm","check"),
    ("07_tien_b3_kl_control.ipynb","b3_kl_control","Tiến","develop"),
    ("08_manh_eeg_to_image_b3.ipynb","eeg_to_image","Mạnh","develop"),
    ("09_thao_cwt_b3.ipynb","cwt","Thảo","develop"),
    ("10_nhuong_cnn_squeezeformer.ipynb","squeezeformer","Nhương","develop"),
    ("11_kien_compare_ensemble.ipynb","b3_kl_control","Kiên","compare"),
    ("12_kien_nested_patient_cv.ipynb","squeezeformer","Kiên + chủ model","cv"),
    ("13_shared_eda_quality.ipynb","b3_kl_control","Tiến + cả nhóm","eda"),
]


SETUP='''
if MODE not in {"check","develop","full_train","all","submit","compare","cv","eda"}:
    raise ValueError("Unknown MODE")
OUT_DIR.mkdir(parents=True,exist_ok=True)
RUNTIME_SOURCE=zlib.decompress(base64.b64decode(RUNTIME_ZLIB)).decode("utf-8")
RUNTIME_SHA256=hashlib.sha256(RUNTIME_SOURCE.encode("utf-8")).hexdigest()
(OUT_DIR/"runtime_pipeline.py").write_text(RUNTIME_SOURCE,encoding="utf-8")

def locate_phase2_root(needs_test=False):
    if DATA_ROOT is not None:
        root=Path(DATA_ROOT)
    else:
        filename="test.csv" if needs_test else "train.csv"
        candidates=[p.parent for p in Path("/kaggle/input").rglob(filename)
                    if (p.parent/("test_eegs" if needs_test else "train_eegs")).is_dir()]
        local=Path("D:/Datasets/hms-harmful-brain-activity-classification")
        if not candidates and (local/filename).is_file():candidates=[local]
        if len(candidates)!=1:raise ValueError("Set DATA_ROOT explicitly: need one official HMS data root")
        root=candidates[0]
    if not (root/("test.csv" if needs_test else "train.csv")).is_file():raise FileNotFoundError("Missing metadata")
    return root

def find_phase2_run(stage,explicit=None):
    if explicit is not None:return Path(explicit)
    candidates=[]
    for base in (Path("/kaggle/input"),OUT_DIR):
        if not base.exists():continue
        for path in base.rglob("config.json"):
            try:config=json.loads(path.read_text(encoding="utf-8"))
            except (OSError,ValueError):continue
            if (config.get("stage")==stage and config.get("completed")
                and config.get("protocol",{}).get("experiment")==EXPERIMENT
                and config["protocol"].get("evaluation_scope")=="development_and_full"
                and config["protocol"].get("runtime_sha256")==RUNTIME_SHA256):candidates.append(path.parent.resolve())
    candidates=list(dict.fromkeys(candidates))
    if len(candidates)!=1:raise ValueError(f"Set an explicit run folder: found {len(candidates)} compatible {stage} runs")
    return candidates[0]

root=locate_phase2_root(needs_test=MODE=="submit")
if MODE=="submit":
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1"
else:
    metadata=pd.read_csv(root/"train.csv")
    # Load old mapping under its original protocol; configure the new recipe only afterwards.
    use_protocol_v7()
    restore_official_fold_vector(SPLIT_DIR,OFFICIAL_MAPPING_ZLIB,OFFICIAL_MANIFEST,OFFICIAL_SHA256,metadata)
    frame,official_manifest=freeze_or_load_split(metadata,SPLIT_DIR,expected_sha256=OFFICIAL_SHA256)
    overrides={}
    if BATCH_SIZE_OVERRIDE is not None:overrides["batch_size"]=int(BATCH_SIZE_OVERRIDE)
    if LR_OVERRIDE is not None:overrides["lr"]=float(LR_OVERRIDE)
    if PRETRAINED_OVERRIDE is not None:overrides["pretrained"]=bool(PRETRAINED_OVERRIDE)
    configure_phase2(EXPERIMENT,seed=SEED,epochs=EPOCHS,amp=USE_AMP,
        runtime_sha256=RUNTIME_SHA256,overrides=overrides)
    PROTOCOL["cwt_cache_dir"]=str(CWT_CACHE_DIR) if CWT_CACHE_DIR is not None else None
    atomic_json(OUT_DIR/"recipe.json",copy.deepcopy(PROTOCOL))
    atomic_json(OUT_DIR/"pipeline_contract.json",{"runtime_sha256":RUNTIME_SHA256,
        "protocol_sha256":json_hash(PROTOCOL),"split_sha256":OFFICIAL_SHA256,
        "experiment":EXPERIMENT,"same_backbone_only_comparison":False,"loss":"KL only",
        "old_phase1_unchanged":True,"training_runs_executed_by_generator":False})
    print(json.dumps(PROTOCOL,ensure_ascii=False,indent=2))
'''

AUDIT='''
if MODE!="submit":
    assert_split_integrity(frame)
    audit=split_audit(frame);audit.to_csv(OUT_DIR/"split_audit.csv",index=False)
    display(audit)
    q_train=normalized_votes(frame[frame.fold.ne(1)])
    q_val=normalized_votes(frame[frame.fold.eq(1)])
    prior=np.repeat(q_train.mean(0,keepdims=True),len(q_val),axis=0)
    atomic_json(OUT_DIR/"prior_baseline.json",{"val_kl":mean_kl_divergence(q_val,prior),
        "prior_source":"development_train_only","not_a_neural_model":True})
    print("LOSS CHECK:",loss_smoke_test())
'''

PREFLIGHT='''
if MODE in {"check","develop","full_train","all","cv"}:
    checks=phase2_preflight(frame,root,OUT_DIR,samples=PREFLIGHT_SAMPLES)
    display(pd.DataFrame(checks))
    if MODE=="check":print("CHECK COMPLETE: no backbone constructed and no training run.")
'''

DEVELOP='''
development_run=None
if MODE in {"develop","all"}:
    if REQUIRE_GPU and not torch.cuda.is_available():raise RuntimeError("Enable Kaggle GPU")
    development_run=OUT_DIR/"development"
    model,development_config=phase2_train(frame,root,development_run,
        restore=RESTORE_DEVELOPMENT_RUN_DIR,num_workers=NUM_WORKERS)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
'''

DEV_EVAL='''
if MODE in {"develop","all"}:
    development_config,summary,reload=phase2_development_evaluation(frame,root,development_run,num_workers=NUM_WORKERS)
    atomic_json(OUT_DIR/"full_training_plan.json",{"development_run":str(development_run),
        "best_epoch":development_config["best_epoch"],"full_train_rows":len(frame),
        "fresh_initialization":True,"not_a_full_fit_validation_score":True})
    display(pd.DataFrame([summary]));print("RELOAD:",reload)
'''

FULL='''
if MODE in {"full_train","all"}:
    if REQUIRE_GPU and not torch.cuda.is_available():raise RuntimeError("Enable Kaggle GPU")
    source=development_run if MODE=="all" else find_phase2_run("development",DEVELOPMENT_RUN_DIR)
    verify_artifact(source,"config.json")
    selected=json.loads((source/"config.json").read_text(encoding="utf-8"))
    if (not selected.get("completed") or selected.get("stage")!="development" or selected["protocol"]!=PROTOCOL
        or selected["metadata_sha256"]!=metadata_hash(frame) or selected["split_sha256"]!=fold_mapping_hash(frame)):
        raise ValueError("Full fit must use the completed matching development recipe and fixed epoch")
    epochs=int(selected["best_epoch"])
    model,full_config=phase2_train(frame,root,OUT_DIR/"full",stage="final",final_epochs=epochs,
        restore=RESTORE_FULL_RUN_DIR,num_workers=NUM_WORKERS)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    if full_config["train_rows"]!=106800:raise ValueError("Expected all 106800 labelled HMS rows")
    atomic_json(OUT_DIR/"full_fit_summary.json",{"rows":full_config["train_rows"],"epochs":epochs,
        "selected_from_development":str(source),"validation_rows":0,"held_out_metric":None})
    ready=json.loads(zlib.decompress(base64.b64decode(SUBMISSION_NOTEBOOK_ZLIB)))
    atomic_json(OUT_DIR/"submit_ready.ipynb",ready)
    print("FULL FIT COMPLETE. Import submit_ready.ipynb, Add Input this output + HMS, GPU ON, Internet OFF.")
'''

SUBMIT='''
if MODE=="submit":
    if REQUIRE_GPU and not torch.cuda.is_available():raise RuntimeError("Enable Kaggle GPU")
    test_metadata=pd.read_csv(root/"test.csv")
    runs=FULL_RUN_DIRS or [find_phase2_run("final")]
    result=phase2_submit(runs,test_metadata,root,SUBMISSION_PATH,num_workers=NUM_WORKERS,
        runtime_sha256=RUNTIME_SHA256)
    if (root/"sample_submission.csv").is_file():
        sample=pd.read_csv(root/"sample_submission.csv")
        if len(sample)==len(result) and set(sample.eeg_id)==set(result.eeg_id):
            result=check_submission(result,sample.eeg_id.to_numpy());result.to_csv(SUBMISSION_PATH,index=False)
    if Path(SUBMISSION_PATH).resolve()!=(OUT_DIR/"submission.csv").resolve():
        shutil.copy2(SUBMISSION_PATH,OUT_DIR/"submission.csv")
    evidence_path=Path(SUBMISSION_PATH).parent/"submission_manifest.json"
    evidence=json.loads(evidence_path.read_text(encoding="utf-8"));evidence["submission_sha256"]=file_sha256(SUBMISSION_PATH)
    atomic_json(evidence_path,evidence)
    if evidence_path.resolve()!=(OUT_DIR/"submission_manifest.json").resolve():shutil.copy2(evidence_path,OUT_DIR/"submission_manifest.json")
    display(result.head());print("submission rows:",len(result))
    if len(result)==1:print("Public example only; hidden score is returned by Kaggle, not this notebook.")
'''

COMPARE='''
if MODE=="compare":
    if not RUN_DIRS and not OOF_RUN_DIRS:raise ValueError("Set RUN_DIRS or OOF_RUN_DIRS to attached result folders")
    if RUN_DIRS:
        table=compare_development_runs(metadata,RUN_DIRS,OUT_DIR/"comparison");display(table)
    if OOF_RUN_DIRS:
        table_oof=compare_oof_runs(metadata,OOF_RUN_DIRS,OUT_DIR/"comparison_oof");display(table_oof)
    print("Equal ensemble uses every listed run with fixed weights. No validation weight search.")
'''

CV='''
if MODE=="cv":
    if REQUIRE_GPU and not torch.cuda.is_available():raise RuntimeError("Enable Kaggle GPU")
    if RESTORE_CV_DIR is not None:
        source=Path(RESTORE_CV_DIR).resolve();target=(OUT_DIR/"cross_validation").resolve()
        if source!=target:
            if target.exists() and any(target.iterdir()):raise FileExistsError("Do not overwrite local CV progress")
            shutil.copytree(source,target)
    complete=phase2_cross_validate(metadata,root,OUT_DIR/"cross_validation",outer_folds=CV_OUTER_FOLDS,num_workers=NUM_WORKERS)
    print("Complete OOF:",complete,"; partial folds are not a final CV result.")
'''

EDA='''
if MODE=="eda":
    distribution=phase2_eda(frame,root,OUT_DIR/"eda",scan_raw=SCAN_RAW_QUALITY,max_raw_windows=RAW_AUDIT_MAX_WINDOWS)
    display(distribution)
    print("Report figures/tables:",OUT_DIR/"eda")
'''

FINAL='''
scope={"mode":MODE,"experiment":EXPERIMENT,"loss":"KL only","test_labels_used":False,
    "runtime_sha256":RUNTIME_SHA256,"evaluation_role":"development-selection" if MODE in {"develop","all"} else MODE}
atomic_json(OUT_DIR/"workflow_summary.json",scope)
if MODE in {"develop","all"}:
    print("Development evaluation:",development_run/"evaluation")
    display(pd.read_csv(development_run/"evaluation/summary.csv"))
elif MODE=="full_train":print("Full model has no independent internal validation score. See development output.")
elif MODE=="cv":print("See cross_validation/cv_status.json and evaluation/extended_metrics.json when all folds complete.")
elif MODE=="compare":
    if RUN_DIRS:display(pd.read_csv(OUT_DIR/"comparison/comparison.csv"))
    if OOF_RUN_DIRS:display(pd.read_csv(OUT_DIR/"comparison_oof/comparison_oof.csv"))
elif MODE=="submit":print("Submission checks only; no hidden ground truth is available locally.")
elif MODE=="eda":display(pd.read_csv(OUT_DIR/"eda/class_distribution.csv"))
else:print("Data/software checks only, no model results.")
if PACK_OUTPUT and MODE!="check":print("OUTPUT ZIP:",package_phase2(OUT_DIR))
'''


def configuration(experiment,member,mode):
    return textwrap.dedent(f'''
    from pathlib import Path
    import os
    MODE = {mode!r}  # check / develop / all / full_train / submit / compare / cv
    EXPERIMENT = {experiment!r}  # b3_kl_control / eeg_to_image / cwt / squeezeformer
    MEMBER = {member!r}
    DATA_ROOT = None  # Official HMS root; auto-detect under /kaggle/input.
    OUT_DIR = Path("/kaggle/working/hms_phase2_"+EXPERIMENT if Path("/kaggle").exists() else "runs/hms_phase2_"+EXPERIMENT)
    SPLIT_DIR = OUT_DIR/"official_v7_split"
    SEED = 42
    EPOCHS = 15
    USE_AMP = True
    REQUIRE_GPU = True
    NUM_WORKERS = 2 if os.name!="nt" else 0
    PREFLIGHT_SAMPLES = 12
    BATCH_SIZE_OVERRIDE = None  # Keep effective-budget differences in the report.
    LR_OVERRIDE = None
    PRETRAINED_OVERRIDE = None  # True only for EEG-to-image by default; record any change.
    CWT_CACHE_DIR = Path("/kaggle/temp/hms_phase2_cwt_cache") if Path("/kaggle").exists() else None
    AUTO_INSTALL_TIMM = True  # Training only. Never download in submit mode.
    OFFLINE_WHEEL_DIR = None  # Attach a folder of compatible timm/dependency wheels if required.
    DEVELOPMENT_RUN_DIR = None  # Completed development folder for a separate full_train session.
    RESTORE_DEVELOPMENT_RUN_DIR = None  # Interrupted/completed run folder for epoch-boundary resume.
    RESTORE_FULL_RUN_DIR = None
    FULL_RUN_DIRS = []  # Submit: completed phase 2 full folders, any of the four methods.
    SUBMISSION_PATH = Path("/kaggle/working/submission.csv") if Path("/kaggle").exists() else OUT_DIR/"submission.csv"
    RUN_DIRS = []  # Compare: development folders. First item is the reference for paired bootstrap.
    OOF_RUN_DIRS = []  # Compare: complete cross_validation folders. Never mix with development.
    CV_OUTER_FOLDS = [0,1,2,3,4]  # Per Kaggle session choose e.g. [0]; restore output next session.
    RESTORE_CV_DIR = None  # Existing cross_validation folder, not its parent output folder.
    SCAN_RAW_QUALITY = False  # EDA: set True to inspect waveform quality, no neural model.
    RAW_AUDIT_MAX_WINDOWS = 200  # EDA: None = all 106800 windows; otherwise explicitly sampled.
    PACK_OUTPUT = True  # CWT temp cache lives outside OUT_DIR and is excluded.
    ''').strip()


def generate(experiment,member,mode,*,ready=False):
    runtime="\n\n".join(inline(m) for m in MODULES)
    digest=hashlib.sha256(runtime.encode()).hexdigest()
    result=[]
    def section(title,description,source,tag,runtime_cell=False):
        result.append(cell("markdown",f"## {title}\n\n{description}"))
        code=source if runtime_cell or tag=="configuration" else (
            "with notebook_logging(OUT_DIR,"+repr(tag)+",settings={'mode':MODE,'experiment':EXPERIMENT}):\n"+
            textwrap.indent(source.strip(),"    "))
        entry=cell("code",code,tag)
        if runtime_cell:entry["metadata"]["tags"].append("runtime")
        result.append(entry)
    result.append(cell("markdown",f'''# HMS — đợt 2: {experiment} — {member}

**Một loss: KL trên nhãn mềm sáu lớp.** Đây là triển khai lấy ý tưởng từ công bố, không tuyên bố tái lập chính xác hay đạt điểm SOTA.

50 giây EEG là ngữ cảnh; chuyên gia gán nhãn 10 giây giữa. Mỗi dòng train dùng đúng `eeg_label_offset_seconds`; không cắt giữa toàn recording. 200 Hz × 50 s = 10.000 điểm/kênh. Kaggle spectrogram dùng ngữ cảnh 600 giây.

**Cách chạy:** Join/accept cuộc thi HMS → Copy & Edit/import notebook → Add Input dữ liệu chính thức (train.csv, train_eegs, train_spectrograms) → GPU ON. Lần đầu dùng MODE=check, sau đó develop. Chỉ model chốt mới dùng all/full_train. Internet ON nếu phải lấy ImageNet weights/timm; inference nộp riêng Internet OFF.

Notebook 11: đặt RUN_DIRS. Notebook 12: đặt EXPERIMENT là model đã chốt, chia CV_OUTER_FOLDS theo quota. Chưa có kết quả mới cho đến khi nhóm chạy.

[Dữ liệu](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data) · [VIPEEGNet](https://www.nature.com/articles/s41746-025-02154-4) · [Sony/CWT](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/discussion/492560) · [CNN–Squeezeformer](https://github.com/darraghdog/kaggle-hms-3rd-place-solution)
'''))
    section("1. Cấu hình", "Notebook đợt 1 giữ nguyên. Các thay đổi batch/LR/pretrained được lưu trong recipe; không coi đây là so sánh chỉ khác backbone.",configuration(experiment,member,"submit" if ready else mode),"configuration")
    section("2. Logger và dependencies", "Ghi stdout/stderr/traceback từ đầu. MODE check không dựng mạng và không cài timm. Submit chỉ cài từ wheel offline đã gắn nếu thiếu.",inline("notebook_support")+'''
import base64,zlib,hashlib,copy,gc,json,os,shutil,sys,subprocess,importlib.util
with notebook_logging(OUT_DIR,"imports",settings={'mode':MODE,'experiment':EXPERIMENT}):
    import torch,numpy as np,pandas as pd
    import scipy,sklearn,pyarrow,matplotlib
if MODE not in {"check","compare","eda"}:
    with notebook_logging(OUT_DIR,"dependencies"):
        needs_timm=EXPERIMENT!="squeezeformer"
        if MODE=="submit" and FULL_RUN_DIRS:
            needs_timm=any(json.loads((Path(run)/"config.json").read_text(encoding="utf-8"))["model_name"]!="cnn_squeezeformer" for run in FULL_RUN_DIRS)
        if importlib.util.find_spec("timm") is None and needs_timm:
            if OFFLINE_WHEEL_DIR is not None:
                subprocess.run([sys.executable,"-m","pip","install","--no-index","--find-links",str(OFFLINE_WHEEL_DIR),"timm>=1.0,<2"],check=True)
            elif MODE!="submit" and AUTO_INSTALL_TIMM:
                subprocess.run([sys.executable,"-m","pip","install","timm>=1.0,<2"],check=True)
            else:raise ImportError("Attach compatible timm wheels; submit never downloads dependencies")
print("Torch:",torch.__version__,"CUDA:",torch.cuda.is_available())
''',"bootstrap",True)
    for i,(name,desc) in enumerate([
        ("constants","Thứ tự sáu lớp cố định trong train, evaluation và submission."),
        ("targets","Nhãn q từ tỷ lệ vote, không đổi thành one-hot khi train."),
        ("evaluation","KL là chính; metric consensus chỉ hỗ trợ phân tích."),
        ("spectrogram_dataset","Nhánh đối chứng giữ nguyên đọc phổ theo offset, log/clip/z-score của v7."),
        ("phase2_cv","Mapping 1.950 bệnh nhân được coordinator đóng băng bằng metadata, không phụ thuộc phiên bản sklearn trên máy mỗi người. Năm outer folds và inner mapping cùng checksum cho mọi model."),
        ("phase2_data","Raw 16 bipolar, lọc 0,5–45 Hz, clip ±1024 µV, scale cố định 128 µV. CWT Morlet w0=6, 64 tần số 0,5–40 Hz, 4 nhóm, 300 time bins. Cache sau transform xác định, trước augmentation; toàn cache float16 khoảng 16,4 GB, không đóng gói vào output."),
        ("phase2_models","EEG-to-image: projection học được + B3 + central pooling (canvas nhỏ hơn paper). CNN–Squeezeformer: CNN downsample 157 token rồi 4 attention/convolution blocks. CWT: B3 4 kênh. Tất cả trả 6 logits."),
        ("competition_support","Loader dispatch theo input_kind; cùng batch keys/ID, cùng kiểm submission."),
        ("split_design","Hỗ trợ audit bệnh nhân; không tìm split theo model score."),
        ("split_design_v5","Mapping cũ đóng băng, chỉ phục hồi và xác minh."),
        ("split_design_v6","Tương thích lịch sử; đợt 2 không dùng test nội bộ v6."),
        ("losses","Helper hybrid chỉ giữ để tương thích code cũ; configure_phase2 luôn chọn KL thuần.")]):
        section(f"3.{i+1}. {name}",desc,inline(name),name,True)
    source=inline("shared_protocol")
    pieces=split_code(source,["def file_sha256","def seed_everything","def train_common","def _train_common_impl","def evaluate_test_once"])
    for i,piece in enumerate(pieces):
        section(f"4.{i+1}. Vòng train và đánh giá dùng chung",["Cấu hình legacy và v7.","Hash/split audit.","KL batchmean, checkpoint, reload và seed.","Ghi log vòng đời và lỗi.","AdamW, AMP, cosine, patience 4; resume last.pt gồm optimizer/scaler/scheduler/RNG.","Export report; test nội bộ bị khóa trong v7."][i],piece,"shared-"+str(i),True)
    section("5. Điều phối đợt 2", "Mỗi epoch dùng mọi dòng train; checkpoint theo KL toàn val. Full fit khởi tạo mới. CV: inner chọn epoch → fit mới outer-train → dự đoán outer holdout. Compare không train.",inline("phase2_support"),"phase2-support",True)
    bundle=ROOT/"artifacts/hms_competition_v7"
    manifest=json.loads((bundle/"split_manifest.json").read_text(encoding="utf-8"))
    records=list(csv.DictReader((bundle/"train_folds.csv").open(encoding="utf-8",newline="")))
    import base64,zlib
    packed=base64.b64encode(zlib.compress(bytes(int(row["fold"]) for row in records),9)).decode()
    assets=f"OFFICIAL_SHA256 = {manifest['fold_sha256']!r}\nOFFICIAL_MANIFEST = {manifest!r}\nOFFICIAL_MAPPING_ZLIB = {packed!r}\nRUNTIME_ZLIB = {compressed_text(runtime)!r}\n"
    if ready:assets+="SUBMISSION_NOTEBOOK_ZLIB = None\n"
    else:
        ready_book=generate(experiment,member,"submit",ready=True)
        assets+="SUBMISSION_NOTEBOOK_ZLIB = "+repr(compressed_text(json.dumps(ready_book,ensure_ascii=False)))+"\n"
    section("6. Mapping và provenance nhúng", "Cùng checksum mapping như đợt 1. Runtime dự phòng chỉ để lưu provenance, code thực thi vẫn hiện rõ ở trên.",assets,"official-assets")
    for title,desc,code,tag in [
        ("7. Đọc metadata và chốt recipe","Submit đọc test.csv ở bước inference, không đọc train.csv. Các mode khác nạp mapping v7 trước khi bật recipe đợt 2.",SETUP,"setup"),
        ("8. Phân phối và baseline prior","Không hứa phân phối giống hệt; audit độ lệch và xác nhận không trùng bệnh nhân. Prior chỉ lấy train.",AUDIT,"audit"),
        ("9. Preflight dữ liệu thật","Kiểm đầy đủ tên file, đọc mẫu đủ lớp/role và xuất hình. Đây không phải audit chất lượng toàn bộ cửa sổ.",PREFLIGHT,"preflight"),
        ("10. Train development","Mặc định 15 epoch tối đa, patience 4 theo KL. Cần GPU. Không full-fit mọi ứng viên khi đang sàng lọc.",DEVELOP,"development"),
        ("11. Reload và đánh giá development","Dựng model mới, nạp best.pt và so toàn dự đoán val. Xuất subgroup theo phiếu/agreement, CI patient bootstrap và đồ thị.",DEV_EVAL,"development-evaluation"),
        ("12. Fresh full fit","Chỉ MODE all/full_train; epoch cố định từ development, mọi 106.800 dòng, không val/early stop. Sinh submit_ready.ipynb để nộp offline.",FULL,"full-training"),
        ("13. Offline submission","Chỉ nạp final weights đầy đủ cùng runtime. Test IDs lấy động từ test.csv. Không dùng sample_submission một dòng để giới hạn hidden test.",SUBMIT,"submission"),
        ("14. Tổng hợp và ensemble","Chỉ MODE compare. Gắn output các model, đặt RUN_DIRS. So cùng validation IDs; paired patient bootstrap. Equal mean cố định, không fit trọng số bằng val.",COMPARE,"comparison"),
        ("15. Xác nhận nested patient CV","Chỉ MODE cv, recipe đã chốt. 5 outer × (inner development + fresh outer fit). Có thể chạy từng fold, restore để gom. Toàn dữ liệu đủ mới có predictions_oof.csv; full-fit CV không được dùng nộp như full-data model.",CV,"cross-validation"),
        ("15b. EDA cho báo cáo","MODE eda không train: bảng/hình hard-soft labels, votes, entropy, patient counts, overlap và inventory. Raw quality tùy chọn; đặt max_windows=None mới là toàn dataset.",EDA,"eda"),
        ("16. Đánh giá cuối và bàn giao","Mỗi notebook kết thúc bằng đánh giá đúng scope, ZIP trọng số/config/log/prediction. Không có nhãn test ẩn để tự tính F1. Cache CWT ngoài output.",FINAL,"final-evaluation")]:
        section(title,desc,code,tag)
    notebook={"cells":result,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},
        "language_info":{"name":"python","version":"3.11"},"hms_phase2":{"runtime_sha256":digest,"experiment":experiment,"loss":"KL only"}},
        "nbformat":4,"nbformat_minor":4}
    verify_source_budget(notebook,experiment+("-submit" if ready else ""))
    return notebook


def main():
    records=[]
    for name,experiment,member,mode in BOOKS:
        book=generate(experiment,member,mode)
        path=ROOT/"notebooks"/name
        path.write_bytes((json.dumps(book,ensure_ascii=False,indent=1)+"\n").encode("utf-8"))
        records.append({"notebook":name,"experiment":experiment,"member":member,"default_mode":mode,
            "cells":len(book["cells"]),"sizes":verify_source_budget(book,name),
            "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"runtime_sha256":book["metadata"]["hms_phase2"]["runtime_sha256"]})
        print(name,records[-1]["sizes"]["ipynb_bytes"],"bytes",len(book["cells"]),"cells")
    report=ROOT/"reports/phase2_release";report.mkdir(exist_ok=True)
    (report/"notebook_manifest.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":main()
