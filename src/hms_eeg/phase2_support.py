"""Research orchestration built on the reviewed v7 training/checkpoint engine."""
import copy
import base64
import gc
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_fscore_support

from .constants import VOTE_COLUMNS, CLASS_NAMES
from .targets import normalized_votes, consensus_indices
from .evaluation import classification_metrics, mean_kl_divergence, validate_probabilities
from .phase2_data import RAW_RECIPE, Phase2EEGDataset
from .phase2_cv import FROZEN_CV_MANIFEST, FROZEN_CV_ZLIB
from .competition_support import V7SpectrogramDataset, v7_loader, build_competition_model, check_submission, mean_submission
from . import shared_protocol as shared
from .shared_protocol import (PROTOCOL, use_protocol_v7, json_hash, file_sha256, metadata_hash,
    fold_mapping_hash, assert_split_integrity, atomic_json, write_artifact_manifest, verify_artifact,
    train_common, predict, verify_validation_reload, export_run_evaluation, load_trained_model)


PHASE2_RECIPES = {
    "b3_kl_control": {"model":"tf_efficientnetv2_b3","input_kind":"kaggle_spec", "input_shape":[8,100,300],
        "batch_size":16,"pretrained":False,"owner":"Tiến", "lr":3e-4},
    "eeg_to_image": {"model":"eeg_to_image_b3","input_kind":"waveform", "input_shape":[16,10000],
        "batch_size":8,"pretrained":True,"owner":"Mạnh", "lr":1e-4},
    "cwt": {"model":"cwt_b3","input_kind":"cwt", "input_shape":[4,64,300],
        "batch_size":16,"pretrained":False,"owner":"Thảo", "lr":3e-4},
    "squeezeformer": {"model":"cnn_squeezeformer","input_kind":"waveform", "input_shape":[16,10000],
        "batch_size":16,"pretrained":False,"owner":"Nhương", "lr":3e-4},
}


def configure_phase2(experiment, *, seed=42, epochs=15, amp=True, runtime_sha256="",
                     overrides=None, evaluation_scope="development_and_full"):
    if experiment not in PHASE2_RECIPES: raise ValueError("Unknown phase 2 experiment")
    recipe=copy.deepcopy(PHASE2_RECIPES[experiment])
    if overrides:
        if set(overrides)-{"batch_size","lr","pretrained","masking"}:
            raise ValueError("Unsupported recipe override")
        recipe.update(overrides)
    use_protocol_v7()
    PROTOCOL.update(version="hms-competition-v7-phase2-kl-v1", experiment=experiment,
        seed=int(seed), epochs=int(epochs), amp=bool(amp), loss="KL(q||softmax(logits));batchmean;no-class-or-vote-weight",
        input_kind=recipe["input_kind"], input_shape=recipe["input_shape"],
        batch_size=recipe["batch_size"], lr=recipe["lr"], pretrained=recipe["pretrained"],
        raw_recipe=copy.deepcopy(RAW_RECIPE), runtime_sha256=runtime_sha256,
        evaluation_scope=evaluation_scope, model_name=recipe["model"],
        preprocess=("v7:full_plus_center;independent-log1p-q995-zscore" if recipe["input_kind"]=="kaggle_spec"
                    else "phase2:row-offset;50s;16-bipolar;0.5-45Hz;clip1024;"+recipe["input_kind"]),
        representation="full_plus_center" if recipe["input_kind"]=="kaggle_spec" else recipe["input_kind"],
        recipe_overrides=overrides or {})
    PROTOCOL["augmentation"]["enabled"]=bool(recipe.get("masking",True))
    if recipe["model"]=="cnn_squeezeformer" and recipe["pretrained"]:
        raise ValueError("No pretrained weights for compact Squeezeformer adaptation")
    if PROTOCOL["batch_size"]<1 or PROTOCOL["epochs"]<1 or PROTOCOL["lr"]<=0:
        raise ValueError("Invalid phase 2 training budget")
    return PROTOCOL


def phase2_input_dir(root, protocol, *, competition=False):
    prefix="test_" if competition else "train_"
    return Path(root)/(prefix+("spectrograms" if protocol["input_kind"]=="kaggle_spec" else "eegs"))


def phase2_manifest(frame):
    return {"metadata_sha256":metadata_hash(frame),"fold_sha256":fold_mapping_hash(frame),
        "protocol_sha256":json_hash(PROTOCOL),"rows":len(frame),"patients":int(frame.patient_id.nunique())}


def phase2_restore(source,target,frame,stage):
    source,target=Path(source).resolve(),Path(target).resolve()
    config=json.loads((source/"config.json").read_text(encoding="utf-8"))
    expected={"model_name":PROTOCOL["model_name"],"stage":stage,"protocol":PROTOCOL,
              "metadata_sha256":metadata_hash(frame),"split_sha256":fold_mapping_hash(frame)}
    if any(config.get(k)!=v for k,v in expected.items()):
        raise ValueError("Restore experiment/stage/data/recipe mismatch")
    if source==target:return
    if target.exists() and any(target.iterdir()):raise FileExistsError("Do not overwrite a newer local run")
    shutil.copytree(source,target)


def phase2_preflight(frame,root,output,*,samples=12):
    """Read real inputs, show signal alignment, no neural construction or training."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    directory=phase2_input_dir(root,PROTOCOL)
    ids=frame.spectrogram_id if PROTOCOL["input_kind"]=="kaggle_spec" else frame.eeg_id
    missing=[int(i) for i in ids.unique() if not (directory/f"{int(i)}.parquet").is_file()]
    if missing:raise FileNotFoundError(f"Missing {len(missing)} input files, first IDs {missing[:8]}")
    # Cover classes and both roles without preferentially keeping easy examples.
    selection=frame.groupby(["split","expert_consensus"],sort=True).head(1).head(samples)
    cls=V7SpectrogramDataset if PROTOCOL["input_kind"]=="kaggle_spec" else Phase2EEGDataset
    dataset=cls(selection,directory,protocol=PROTOCOL,training=False)
    checks=[]; first=None
    for i,row in enumerate(selection.itertuples()):
        start=time.perf_counter()
        if isinstance(dataset,Phase2EEGDataset): item,quality=dataset.item_with_quality(i)
        else:item,quality=dataset[i],{}
        x=item["inputs"]
        if not torch.isfinite(x).all() or list(x.shape)!=PROTOCOL["input_shape"]:
            raise ValueError("Preflight invalid input")
        if first is None:first=x.numpy()
        checks.append({"label_id":int(row.label_id),"eeg_id":int(row.eeg_id),"split":row.split,
            "shape":list(x.shape),"finite":True,"seconds":time.perf_counter()-start,**quality})
    atomic_json(output/"preflight.json",{"checks":checks,"model_constructed":False,
        "neural_training_run":False,"all_input_file_ids_checked":int(ids.nunique()),
        "quality_audit_scope":"sampled_windows_not_full_dataset"})
    if first is not None:
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(12,4),constrained_layout=True)
        if first.ndim==2:
            t=np.arange(first.shape[-1])/200
            for ch in range(4):ax.plot(t,first[ch]+ch*5,label=str(RAW_RECIPE["pairs"][ch]))
            ax.axvspan(20,30,color="orange",alpha=.2,label="Annotated centre")
            ax.set_xlabel("Seconds from row-specific window start"); ax.legend(fontsize=7)
        else:ax.imshow(first[0],aspect="auto",origin="lower");ax.set_xlabel("Time bin")
        ax.set_title(PROTOCOL["experiment"]+" — preflight example, not a model prediction")
        fig.savefig(output/"input_example.png",dpi=120);plt.close(fig)
    return checks


def phase2_train(frame,root,output,*,stage="development",final_epochs=None,restore=None,num_workers=0):
    output=Path(output)
    if restore is not None:phase2_restore(restore,output,frame,stage)
    # Never download weights merely to resume/reload an existing checkpoint.
    factory=lambda:build_competition_model(PROTOCOL["model_name"],PROTOCOL,
        pretrained=bool(PROTOCOL["pretrained"] and not (output/"last.pt").exists()))
    return train_common(factory,frame,phase2_input_dir(root,PROTOCOL),output,phase2_manifest(frame),
        model_name=PROTOCOL["model_name"],seed=PROTOCOL["seed"],stage=stage,
        final_epochs=final_epochs,resume=True,num_workers=num_workers,progress_every=100)


def phase2_development_evaluation(frame,root,run,*,num_workers=0):
    factory=lambda:build_competition_model(PROTOCOL["model_name"],PROTOCOL,pretrained=False)
    model,config,reload=verify_validation_reload(factory,frame,phase2_input_dir(root,PROTOCOL),run,
        device="cuda" if torch.cuda.is_available() else "cpu",num_workers=num_workers)
    summary=export_run_evaluation(frame,run)
    phase2_prediction_report(frame[frame.fold.eq(1)],pd.read_csv(Path(run)/"predictions_val.csv"),
        Path(run)/"evaluation",bootstrap_samples=1000)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return config,summary,reload


def phase2_prediction_report(reference,predictions,output,*,bootstrap_samples=1000,seed=42):
    """Patient bootstrap reflects clustered rows, not training-seed uncertainty."""
    if reference.label_id.duplicated().any() or predictions.label_id.duplicated().any() or set(reference.label_id)!=set(predictions.label_id):
        raise ValueError("Evaluation IDs must match exactly")
    aligned=reference.merge(predictions,on="label_id",validate="one_to_one",suffixes=("_target",""))
    q=normalized_votes(reference)
    p=reference[["label_id"]].merge(predictions,on="label_id",validate="one_to_one")[list(VOTE_COLUMNS)].to_numpy()
    validate_probabilities(p)
    eps=1e-12
    row_kl=np.where(q>0,q*(np.log(np.clip(q,eps,1))-np.log(np.clip(p,eps,1))),0).sum(1)
    per=reference[["label_id","patient_id","expert_consensus"]].copy()
    per["kl"]=row_kl;per["votes"]=reference[list(VOTE_COLUMNS)].sum(1).to_numpy()
    per["agreement"]=q.max(1);per["soft_brier"]=((p-q)**2).sum(1)
    per["vote_group"]=np.where(per.votes>=10,">=10","<10")
    per["agreement_group"]=pd.cut(per.agreement,[0,.5,.8,1.00001],include_lowest=True).astype(str)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    per.to_csv(out/"per_sample_errors.csv",index=False)
    for column in ("expert_consensus","vote_group","agreement_group"):
        per.groupby(column,observed=True).agg(rows=("kl","size"),patients=("patient_id","nunique"),
            kl=("kl","mean"),soft_brier=("soft_brier","mean")).to_csv(out/f"subgroup_{column}.csv")
    patient=per.groupby("patient_id").agg(kl_sum=("kl","sum"),rows=("kl","size"))
    rng=np.random.default_rng(seed); draws=[]
    for _ in range(bootstrap_samples):
        sample=patient.iloc[rng.integers(0,len(patient),len(patient))]
        draws.append(float(sample.kl_sum.sum()/sample.rows.sum()))
    metrics=classification_metrics(q,p,consensus_indices(reference.expert_consensus))
    metrics.update(patient_mean_kl=float(per.groupby("patient_id").kl.mean().mean()),
        soft_brier=float(per.soft_brier.mean()),
        kl_patient_cluster_bootstrap_ci95=np.quantile(draws,[.025,.975]).tolist() if draws else None,
        ci_scope="evaluation-patient resampling; not model-selection correction or seed variance")
    atomic_json(out/"extended_metrics.json",metrics)
    matrix=np.asarray(metrics["confusion_matrix"])
    pd.DataFrame(matrix,index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(out/"confusion_matrix.csv")
    precision,recall,f1,support=precision_recall_fscore_support(
        consensus_indices(reference.expert_consensus),p.argmax(1),labels=np.arange(6),zero_division=0)
    pd.DataFrame({"class":CLASS_NAMES,"precision":precision,"recall":recall,"f1":f1,"support":support}).to_csv(out/"per_class.csv",index=False)
    reliability=[]
    for c,name in enumerate(CLASS_NAMES):
        bins=np.minimum((p[:,c]*10).astype(int),9)
        for b in range(10):
            mask=bins==b
            if mask.any():reliability.append({"class":name,"bin":b,"rows":int(mask.sum()),
                "mean_predicted":float(p[mask,c].mean()),"mean_soft_target":float(q[mask,c].mean())})
    pd.DataFrame(reliability).to_csv(out/"soft_reliability.csv",index=False)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,6),constrained_layout=True)
    ax.imshow(matrix,cmap="Blues");ax.set_xticks(range(6),CLASS_NAMES);ax.set_yticks(range(6),CLASS_NAMES)
    ax.set(xlabel="Predicted consensus",ylabel="Expert consensus",title="Classification errors (secondary to soft-label KL)")
    fig.savefig(out/"confusion_matrix.png",dpi=120);plt.close(fig)
    return metrics


def phase2_eda(frame,root,output,*,scan_raw=False,max_raw_windows=200):
    """Report-ready metadata EDA plus explicitly sampled/complete raw quality scan."""
    import matplotlib.pyplot as plt
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    q=normalized_votes(frame);votes=frame[list(VOTE_COLUMNS)].sum(1).to_numpy()
    entropy=-(q*np.log(q.clip(1e-12))).sum(1)
    per=frame[["label_id","patient_id","eeg_id","expert_consensus","split"]].copy()
    per["votes"]=votes;per["agreement"]=q.max(1);per["entropy"]=entropy
    per.to_csv(out/"annotation_statistics.csv",index=False)
    split_audit_table=[]
    for role,part in frame.groupby("split"):
        qq=normalized_votes(part);yy=consensus_indices(part.expert_consensus)
        for c,name in enumerate(CLASS_NAMES):
            split_audit_table.append({"split":role,"class":name,"rows":int((yy==c).sum()),
                "hard_fraction":float((yy==c).mean()),"soft_fraction":float(qq[:,c].mean()),
                "patients_with_consensus":int(part.loc[yy==c,"patient_id"].nunique())})
    distribution=pd.DataFrame(split_audit_table);distribution.to_csv(out/"class_distribution.csv",index=False)
    frame.groupby("patient_id").agg(windows=("label_id","size"),eegs=("eeg_id","nunique")).to_csv(out/"patient_counts.csv")
    groups=[]
    for eeg,part in frame.groupby("eeg_id"):
        offsets=np.sort(part.eeg_label_offset_seconds.to_numpy())
        gaps=np.diff(offsets)
        groups.append({"eeg_id":int(eeg),"windows":len(part),"duplicate_offsets":int(pd.Series(offsets).duplicated().sum()),
            "adjacent_pairs":len(gaps),"adjacent_overlapping_50s":int((gaps<50).sum()),
            "median_adjacent_start_gap_seconds":float(np.median(gaps)) if len(gaps) else None})
    pd.DataFrame(groups).to_csv(out/"window_overlap.csv",index=False)
    missing={}
    for folder,column in (("train_eegs","eeg_id"),("train_spectrograms","spectrogram_id")):
        missing[folder]=[int(v) for v in frame[column].unique() if not (Path(root)/folder/f"{int(v)}.parquet").is_file()]
    atomic_json(out/"data_inventory.json",{"rows":len(frame),"patients":int(frame.patient_id.nunique()),
        "eegs":int(frame.eeg_id.nunique()),"spectrograms":int(frame.spectrogram_id.nunique()),
        "missing_file_ids":missing,"quality_scan_requested":scan_raw,
        "interpretation":"metadata similarity does not guarantee identical signal distributions or no overfitting"})
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    distribution.pivot(index="class",columns="split",values="hard_fraction").plot.bar(ax=axes[0,0],title="Consensus class fraction")
    distribution.pivot(index="class",columns="split",values="soft_fraction").plot.bar(ax=axes[0,1],title="Mean soft-vote distribution")
    axes[1,0].hist(votes,bins=40);axes[1,0].set(title="Expert votes per window",xlabel="Votes")
    axes[1,1].hist(entropy,bins=40);axes[1,1].set(title="Expert disagreement",xlabel="Entropy(q), nats")
    fig.savefig(out/"metadata_eda.png",dpi=150);plt.close(fig)
    if scan_raw:
        selected=frame if max_raw_windows is None else frame.sample(n=min(len(frame),int(max_raw_windows)),random_state=42)
        selected=selected.sort_values(["eeg_id","eeg_label_offset_seconds","label_id"])
        recipe=copy.deepcopy(PROTOCOL);recipe.update(input_kind="waveform",input_shape=[16,10000])
        ds=Phase2EEGDataset(selected,Path(root)/"train_eegs",protocol=recipe,training=False)
        rows=[]
        for i,row in enumerate(selected.itertuples()):
            _,quality=ds.item_with_quality(i)
            rows.append({"label_id":int(row.label_id),"eeg_id":int(row.eeg_id),"patient_id":int(row.patient_id),**quality})
            if (i+1)%1000==0:print("Raw quality windows:",i+1,"/",len(selected),flush=True)
        pd.DataFrame(rows).to_csv(out/"raw_quality.csv",index=False)
        atomic_json(out/"raw_quality_scope.json",{"windows":len(selected),"total_windows":len(frame),
            "complete_scan":len(selected)==len(frame),"sampling":"all" if len(selected)==len(frame) else "fixed_seed42_uniform_window_sample",
            "no_samples_dropped":True,"no_neural_model_used":True})
    return distribution


def phase2_submit(runs,metadata,root,output,*,num_workers=0,weights=None,runtime_sha256=None):
    """Dynamic hidden-test inference: no train.csv reads, no optimizer, no downloads."""
    predictions=[];evidence=[]
    if metadata.empty or metadata.eeg_id.duplicated().any():raise ValueError("Expected unique nonempty test EEG IDs")
    device="cuda" if torch.cuda.is_available() else "cpu"
    for directory in runs:
        directory=Path(directory);config=json.loads((directory/"config.json").read_text(encoding="utf-8"))
        protocol=config["protocol"]
        if (not config.get("completed") or config.get("stage")!="final"
            or config.get("training_scope")!="all_labeled_rows" or config.get("train_rows")!=106800
            or config.get("labeled_rows")!=106800 or protocol.get("evaluation_scope")!="development_and_full"
            or not protocol.get("version","").startswith("hms-competition-v7-phase2")
            or protocol.get("class_order")!=list(VOTE_COLUMNS)):
            raise ValueError("Submission requires completed phase 2 full fit on all 106800 rows, not CV weights")
        if runtime_sha256 is not None and protocol.get("runtime_sha256")!=runtime_sha256:
            raise ValueError("Use submit_ready from the same runtime release as training")
        manifest=json.loads((directory/"artifact_manifest.json").read_text(encoding="utf-8"))
        for name in ("config.json","final.pt"):
            if manifest["files"][name]["sha256"]!=file_sha256(directory/name):raise ValueError("Submission artifact hash mismatch")
        model=build_competition_model(config["model_name"],protocol,pretrained=False).to(device)
        if hashlib.sha256(str(model).encode()).hexdigest()!=config["model_signature"]:
            raise ValueError("Saved model architecture/library mismatch")
        model.load_state_dict(torch.load(directory/"final.pt",map_location=device,weights_only=True),strict=True)
        model.eval()
        loader=v7_loader(metadata,phase2_input_dir(root,protocol,competition=True),protocol,
            training=False,competition=True,num_workers=num_workers)
        ids=[];values=[]
        if torch.cuda.is_available():torch.cuda.synchronize()
        inference_start=time.perf_counter()
        with torch.inference_mode():
            for batch in loader:
                logits=model(batch["inputs"].to(device))
                if logits.shape!=(len(batch["eeg_id"]),6) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid inference logits")
                ids.extend(batch["eeg_id"].tolist());values.append(logits.float().softmax(1).cpu().numpy())
        pred=pd.DataFrame(np.concatenate(values),columns=VOTE_COLUMNS);pred.insert(0,"eeg_id",ids)
        predictions.append(check_submission(pred,metadata.eeg_id.to_numpy()))
        if torch.cuda.is_available():torch.cuda.synchronize()
        inference_seconds=time.perf_counter()-inference_start
        evidence.append({"experiment":protocol["experiment"],"checkpoint_sha256":file_sha256(directory/"final.pt"),
            "trained_rows":config["train_rows"],"pretrained_downloaded":False,
            "inference_seconds_including_input_processing":inference_seconds,
            "inference_rows_per_second":len(ids)/max(inference_seconds,1e-9),
            "timing_scope":"loader/preprocessing/forward/copy-to-CPU; excludes dependency setup and weight loading"})
        del model,loader;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    result=mean_submission(predictions,metadata.eeg_id.to_numpy(),weights)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);result.to_csv(output,index=False)
    atomic_json(output.parent/"submission_manifest.json",{"rows":len(result),"models":evidence,
        "test_labels_used":False,"scope":"public_preview" if len(result)==1 else "Kaggle-supplied-test-rows",
        "submission_sha256":file_sha256(output)})
    return result


def _design_nested_patient_mapping(metadata,*,seed=42):
    """Freeze labels -> 5 outer folds, then 10 inner folds in each outer train.

    All outer data are excluded from checkpoint selection. Existing ten-fold
    trainer is reused *inside* outer-train only. No score-dependent reroll.
    """
    frame=metadata.sort_values("label_id").reset_index(drop=True).copy()
    y=consensus_indices(frame.expert_consensus)
    outer=np.full(len(frame),-1,dtype=int)
    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    for fold,(_,index) in enumerate(splitter.split(frame,y,frame.patient_id)):outer[index]=fold
    result=frame[["label_id","patient_id","eeg_id","spectrogram_id"]].copy();result["outer_fold"]=outer
    for fold in range(5):
        subset=frame.loc[outer!=fold];inner=np.full(len(frame),-1,dtype=int)
        splitter=StratifiedGroupKFold(10,shuffle=True,random_state=seed+100+fold)
        for part,(_,index) in enumerate(splitter.split(subset,consensus_indices(subset.expert_consensus),subset.patient_id)):
            inner[subset.index[index]]=part
        result[f"inner_for_outer_{fold}"]=inner
    for column in ("patient_id","eeg_id","spectrogram_id"):
        if result.groupby(column).outer_fold.nunique().gt(1).any():raise ValueError("CV group leakage")
    return result


def nested_patient_mapping(metadata,*,seed=42):
    if metadata_hash(metadata)!=FROZEN_CV_MANIFEST["metadata_sha256"]:
        # Software fixtures / coordinator research only. Released notebooks pin
        # official metadata before this function and never take this fallback.
        return _design_nested_patient_mapping(metadata,seed=seed)
    if seed!=42:raise ValueError("CV split is frozen at seed 42; model seed may differ separately")
    payload=zlib.decompress(base64.b64decode(FROZEN_CV_ZLIB))
    if hashlib.sha256(payload).hexdigest()!=FROZEN_CV_MANIFEST["patient_mapping_sha256"]:
        raise ValueError("Frozen CV patient mapping checksum mismatch")
    patients=pd.read_csv(io.BytesIO(payload))
    frame=metadata.sort_values("label_id").reset_index(drop=True)
    result=frame[["label_id","patient_id","eeg_id","spectrogram_id"]].merge(patients,on="patient_id",validate="many_to_one")
    canonical=result.to_csv(index=False,lineterminator="\n").encode()
    if hashlib.sha256(canonical).hexdigest()!=FROZEN_CV_MANIFEST["row_mapping_sha256"]:
        raise ValueError("Frozen CV row reconstruction checksum mismatch")
    return result


def phase2_cross_validate(metadata,root,output,*,outer_folds=(0,1,2,3,4),num_workers=0):
    """One locked recipe; inner early stopping -> fresh outer-train fit -> outer OOF.

    Resume at epoch boundaries in each fit. Partial fold outputs are explicitly
    partial; a complete OOF report requires each label exactly once.
    """
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    original=copy.deepcopy(PROTOCOL)
    mapping=nested_patient_mapping(metadata,seed=42)
    payload=mapping.to_csv(index=False,lineterminator="\n").encode()
    path=output/"nested_mapping.csv"
    if path.exists() and path.read_bytes()!=payload:raise ValueError("Existing CV mapping differs; do not reroll")
    path.write_bytes(payload)
    atomic_json(output/"nested_mapping_manifest.json",{"sha256":hashlib.sha256(payload).hexdigest(),
        "seed":42,"rows":len(mapping),"outer_folds":5,"inner_folds":10,
        "selection":"inner fold 1 only; outer held out from all fits and epoch selection"})
    if len(set(outer_folds))!=len(outer_folds) or not set(outer_folds).issubset(range(5)):
        raise ValueError("Choose distinct outer folds 0..4")
    try:
        for fold in outer_folds:
            PROTOCOL.clear();PROTOCOL.update(copy.deepcopy(original))
            PROTOCOL.update(evaluation_scope="outer_train_only_not_submission",outer_fold=int(fold),
                            nested_mapping_sha256=hashlib.sha256(payload).hexdigest())
            joined=metadata.merge(mapping[["label_id","outer_fold",f"inner_for_outer_{fold}"]],on="label_id",validate="one_to_one")
            fit=joined[joined.outer_fold.ne(fold)].copy()
            fit["fold"]=fit[f"inner_for_outer_{fold}"];fit["split"]=np.where(fit.fold.eq(1),"val","train")
            holdout=joined[joined.outer_fold.eq(fold)].copy()
            assert_split_integrity(fit)
            if set(fit.patient_id)&set(holdout.patient_id):raise ValueError("Outer patient leakage")
            folder=output/f"outer_{fold}"
            model,dev=phase2_train(fit,root,folder/"inner_development",num_workers=num_workers)
            del model;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
            model,final=phase2_train(fit,root,folder/"outer_fit",stage="final",final_epochs=dev["best_epoch"],num_workers=num_workers)
            loader=v7_loader(holdout,phase2_input_dir(root,PROTOCOL),PROTOCOL,training=False,num_workers=num_workers)
            predictions=predict(model,loader,next(model.parameters()).device)
            predictions.to_csv(folder/"predictions_outer.csv",index=False)
            phase2_prediction_report(holdout,predictions,folder/"evaluation")
            atomic_json(folder/"outer_evidence.json",{"outer_fold":fold,"outer_patients":int(holdout.patient_id.nunique()),
                "inner_selected_epoch":dev["best_epoch"],"outer_used_for_early_stopping":False,
                "model_signature":final["model_signature"],"protocol":copy.deepcopy(PROTOCOL),
                "metadata_sha256":metadata_hash(metadata),"nested_mapping_sha256":hashlib.sha256(payload).hexdigest(),
                "predictions_sha256":file_sha256(folder/"predictions_outer.csv")})
            del model,loader;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        paths=sorted(output.glob("outer_*/predictions_outer.csv"))
        tables=[]
        for p in paths:
            evidence=json.loads((p.parent/"outer_evidence.json").read_text(encoding="utf-8"))
            expected=copy.deepcopy(original);expected.update(evaluation_scope="outer_train_only_not_submission",
                outer_fold=evidence["outer_fold"],nested_mapping_sha256=hashlib.sha256(payload).hexdigest())
            if (evidence["protocol"]!=expected or evidence["metadata_sha256"]!=metadata_hash(metadata)
                or evidence["predictions_sha256"]!=file_sha256(p)):
                raise ValueError("Mixed CV recipes/metadata or modified predictions")
            tables.append(pd.read_csv(p))
        all_predictions=pd.concat(tables,ignore_index=True)
        complete=len(paths)==5 and set(all_predictions.label_id)==set(metadata.label_id) and not all_predictions.label_id.duplicated().any()
        all_predictions.to_csv(output/("predictions_oof.csv" if complete else "predictions_partial_oof.csv"),index=False)
        atomic_json(output/"cv_status.json",{"complete":complete,"folds_available":len(paths),
            "rows":len(all_predictions),"recipe":original,"outer_used_for_selection":False,
            "metadata_sha256":metadata_hash(metadata),"nested_mapping_sha256":hashlib.sha256(payload).hexdigest(),
            "predictions_sha256":file_sha256(output/("predictions_oof.csv" if complete else "predictions_partial_oof.csv")),
            "scope":"fixed-shortlist robustness; prior development-based selection must be disclosed"})
        if complete:phase2_prediction_report(metadata,all_predictions,output/"evaluation",bootstrap_samples=2000)
        return complete
    finally:
        PROTOCOL.clear();PROTOCOL.update(original)


def compare_development_runs(metadata,runs,output,*,bootstrap_samples=2000):
    """Only same patient holdout/IDs; no full-fit scores disguised as validation."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    rows=[];predictions=[];reference=None;contract=None;configs=[]
    for run in map(Path,runs):
        config=json.loads((run/"config.json").read_text(encoding="utf-8"))
        if config.get("stage")!="development" or not config.get("completed"):
            raise ValueError("Comparison needs completed development runs")
        if metadata_hash(metadata)!=config["metadata_sha256"]:raise ValueError("Comparison metadata mismatch")
        verify_artifact(run,"config.json");verify_artifact(run,"predictions_val.csv")
        pred=pd.read_csv(run/"predictions_val.csv")
        ref=metadata[metadata.label_id.isin(pred.label_id)].copy()
        key=(config["split_sha256"],tuple(sorted(ref.label_id)),tuple(config["protocol"]["class_order"]))
        if contract is not None and key!=contract:raise ValueError("Cannot compare different validation splits or class orders")
        contract=key;reference=ref
        result=phase2_prediction_report(ref,pred,output/(run.parent.name+"_"+run.name+"_"+
            hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:8]),bootstrap_samples=bootstrap_samples)
        rows.append({"run":str(run),"model":config["model_name"],"experiment":config["protocol"].get("experiment","phase1"),
            "loss":json.dumps(config["protocol"]["loss"],ensure_ascii=False),
            "pretrained":config["protocol"].get("pretrained"),"input":config["protocol"].get("input_kind","kaggle_spec"),
            "seed":config["seed"],"kl":result["mean_kl"],"macro_f1":result["macro_f1"],
            "soft_brier":result["soft_brier"],"parameters":config["parameters"],
            "training_seconds":config["elapsed_seconds"],"best_epoch":config["best_epoch"]})
        predictions.append(ref[["label_id"]].merge(pred,on="label_id",validate="one_to_one"));configs.append(config)
    if not predictions:raise ValueError("Set RUN_DIRS to completed development folders")
    pd.DataFrame(rows).sort_values("kl").to_csv(output/"comparison.csv",index=False)
    # Align explicitly by IDs again; never rely on run CSV row order.
    matrices=[reference[["label_id"]].merge(p,on="label_id",validate="one_to_one")[list(VOTE_COLUMNS)].to_numpy() for p in predictions]
    ensemble=reference[["label_id"]].copy()
    ensemble[list(VOTE_COLUMNS)]=sum(matrices)/len(matrices)
    ensemble.to_csv(output/"predictions_val_equal_ensemble.csv",index=False)
    phase2_prediction_report(reference,ensemble,output/"equal_ensemble",bootstrap_samples=bootstrap_samples)
    q=normalized_votes(reference);eps=1e-12
    losses=[np.where(q>0,q*(np.log(np.clip(q,eps,1))-np.log(np.clip(p,eps,1))),0).sum(1) for p in matrices]
    paired=[];rng=np.random.default_rng(42)
    for i in range(1,len(losses)):
        data=pd.DataFrame({"patient_id":reference.patient_id.to_numpy(),"difference":losses[i]-losses[0]})
        cluster=data.groupby("patient_id").agg(total=("difference","sum"),n=("difference","size"))
        samples=[]
        for _ in range(bootstrap_samples):
            s=cluster.iloc[rng.integers(0,len(cluster),len(cluster))];samples.append(float(s.total.sum()/s.n.sum()))
        paired.append({"candidate":rows[i]["run"],"reference":rows[0]["run"],
            "delta_kl":float(data.difference.mean()),"ci95":np.quantile(samples,[.025,.975]).tolist(),
            "negative_favours_candidate":True,"scope":"development; does not correct repeated model selection"})
    atomic_json(output/"paired_patient_bootstrap.json",paired)
    atomic_json(output/"comparison_scope.json",{"rows":len(reference),"runs":len(runs),
        "ensemble_members":list(map(str,runs)),"weights":"fixed_equal;not_fitted_on_validation",
        "test_labels_used":False,"evaluation_role":"development-selection-not-independent-test",
        "losses_differ":len({json.dumps(c["protocol"]["loss"],sort_keys=True) for c in configs})>1})
    return pd.DataFrame(rows).sort_values("kl")


def compare_oof_runs(metadata,runs,output,*,bootstrap_samples=2000):
    """Locked equal blend and paired comparisons on complete compatible outer OOF."""
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    contract=None;tables=[];rows=[];losses=[]
    q=normalized_votes(metadata);eps=1e-12
    for run in map(Path,runs):
        status=json.loads((run/"cv_status.json").read_text(encoding="utf-8"))
        path=run/"predictions_oof.csv"
        if (not status.get("complete") or status["metadata_sha256"]!=metadata_hash(metadata)
            or status["predictions_sha256"]!=file_sha256(path)):
            raise ValueError("Need complete, unmodified OOF predictions for the same metadata")
        key=(status["nested_mapping_sha256"],tuple(status["recipe"]["class_order"]))
        if contract is not None and key!=contract:raise ValueError("OOF split/class order mismatch")
        contract=key;pred=pd.read_csv(path)
        result=phase2_prediction_report(metadata,pred,output/(run.parent.name+"_"+run.name+"_"+
            hashlib.sha256(str(run.resolve()).encode()).hexdigest()[:8]),bootstrap_samples=bootstrap_samples)
        matrix=metadata[["label_id"]].merge(pred,on="label_id",validate="one_to_one")[list(VOTE_COLUMNS)].to_numpy()
        tables.append(matrix);losses.append(np.where(q>0,q*(np.log(np.clip(q,eps,1))-np.log(np.clip(matrix,eps,1))),0).sum(1))
        rows.append({"run":str(run),"experiment":status["recipe"]["experiment"],"kl":result["mean_kl"],
            "macro_f1":result["macro_f1"],"soft_brier":result["soft_brier"],"seed":status["recipe"]["seed"]})
    if not rows:raise ValueError("Set OOF_RUN_DIRS to complete cross_validation folders")
    table=pd.DataFrame(rows).sort_values("kl");table.to_csv(output/"comparison_oof.csv",index=False)
    blend=metadata[["label_id"]].copy();blend[list(VOTE_COLUMNS)]=sum(tables)/len(tables)
    blend.to_csv(output/"predictions_oof_equal_ensemble.csv",index=False)
    phase2_prediction_report(metadata,blend,output/"equal_ensemble",bootstrap_samples=bootstrap_samples)
    paired=[];rng=np.random.default_rng(42)
    for i in range(1,len(losses)):
        per=pd.DataFrame({"patient_id":metadata.patient_id.to_numpy(),"delta":losses[i]-losses[0]})
        cluster=per.groupby("patient_id").agg(total=("delta","sum"),n=("delta","size"));draws=[]
        for _ in range(bootstrap_samples):
            s=cluster.iloc[rng.integers(0,len(cluster),len(cluster))];draws.append(float(s.total.sum()/s.n.sum()))
        paired.append({"candidate":rows[i]["run"],"reference":rows[0]["run"],"delta_kl":float(per.delta.mean()),
            "ci95":np.quantile(draws,[.025,.975]).tolist(),"negative_favours_candidate":True})
    atomic_json(output/"paired_oof_patient_bootstrap.json",paired)
    atomic_json(output/"scope.json",{"members":list(map(str,runs)),"weights":"fixed_equal_no_OOF_fitting",
        "scope":"outer OOF; fixed-shortlist selection history disclosed; bootstrap not seed variance",
        "test_labels_used":False})
    return table


def package_phase2(output):
    output=Path(output);archive=output/"phase2_outputs.zip"
    files=[p for p in output.rglob("*") if p.is_file() and p.suffix not in {".zip",".tmp"}]
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for p in files:z.write(p,p.relative_to(output))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError("Output archive CRC failed")
    return archive
