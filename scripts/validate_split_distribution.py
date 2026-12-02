"""Reproducible descriptive split audit and train/validation-only learning checks.

No model is evaluated on internal test. Full test metadata and unlabelled signal
summaries are used only for a disclosed split-design audit, not to rank backbones.
"""
import argparse
import json
import os
from itertools import combinations
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import roc_auc_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.shared_protocol import file_sha256,metadata_hash,assert_split_integrity,split_audit,patient_coverage_audit
from hms_eeg.split_design import validate_holdout_design
from hms_eeg.split_design_v5 import validate_v5,DESIGN_V5,pairwise_distribution_audit
from hms_eeg.targets import normalized_votes,consensus_indices
from hms_eeg.constants import CLASS_NAMES,VOTE_COLUMNS
from hms_eeg.evaluation import classification_metrics


def enrich(frame):
    frame=frame.copy();q=normalized_votes(frame)
    frame["votes"]=frame[list(VOTE_COLUMNS)].sum(axis=1)
    frame["high_votes"]=(frame.votes>=10).astype(float)
    frame["agreement"]=q.max(axis=1)
    frame["entropy"]=-(q*np.log(np.maximum(q,1e-12))).sum(axis=1)
    frame["split"]=np.where(frame.fold.eq(0),"test",np.where(frame.fold.eq(1),"val","train"))
    for i,name in enumerate(CLASS_NAMES):frame[f"soft_{name}"]=q[:,i]
    return frame


def metadata_tables(frame,version):
    rows=[]
    for split,d in frame.groupby("split"):
        groups=d.groupby("patient_id").size()
        rows.append({"version":version,"split":split,"rows":len(d),"patients":len(groups),
            "agreement":d.agreement.mean(),"entropy":d.entropy.mean(),"high_votes_fraction":d.high_votes.mean(),
            "median_segments_per_patient":groups.median(),"q90_segments_per_patient":groups.quantile(.9),
            "max_segments_per_patient":int(groups.max())})
    joint=[];total=len(frame)
    for c,name in enumerate(CLASS_NAMES):
        ref=frame[consensus_indices(frame.expert_consensus)==c]
        for split,d in frame.groupby("split"):
            sub=d[consensus_indices(d.expert_consensus)==c];counts=sub.groupby("patient_id").size()
            joint.append({"version":version,"split":split,"class":name,"rows":len(sub),"patients":len(counts),
                "fraction":len(sub)/len(d),"fraction_gap_to_all_pp":100*(len(sub)/len(d)-len(ref)/total),
                "high_votes_fraction":sub.high_votes.mean(),"high_votes_gap_to_all_pp":100*(sub.high_votes.mean()-ref.high_votes.mean()),
                "agreement":sub.agreement.mean(),"entropy":sub.entropy.mean(),
                "largest_patient_share":counts.max()/counts.sum(),
                "effective_patients":float(counts.sum()**2/(counts.astype(float)**2).sum())})
    return pd.DataFrame(rows),pd.DataFrame(joint)


def distance_rows(frame,columns,version,scope):
    output=[]
    for cls in ("ALL",*CLASS_NAMES):
        d=frame if cls=="ALL" else frame[consensus_indices(frame.expert_consensus)==CLASS_NAMES.index(cls)]
        for unit in ("segment","patient_median"):
            values=d if unit=="segment" else d.groupby(["split","patient_id"])[columns].median().reset_index()
            for reference,role in combinations(("train","val","test"),2):
                a=values[values.split.eq(reference)]
                b=values[values.split.eq(role)]
                for feature in columns:
                    x=a[feature].to_numpy(float);y=b[feature].to_numpy(float)
                    scale=np.sqrt((x.var(ddof=1)+y.var(ddof=1))/2)
                    delta=float(y.mean()-x.mean())
                    output.append({"version":version,"scope":scope,"class":cls,"unit":unit,"comparison":f"{reference}_vs_{role}",
                        "feature":feature,"train_mean":x.mean(),"holdout_mean":y.mean(),"n_train":len(x),"n_holdout":len(y),
                        "ks_distance":float(ks_2samp(x,y,method="asymp").statistic),
                        "standardized_mean_difference":delta/scale if scale>1e-12 else (0. if abs(delta)<1e-12 else np.nan)})
    return pd.DataFrame(output)


def bootstrap_mean(values,groups,seed=42,iterations=1000):
    records=pd.DataFrame({"v":values,"g":groups}).groupby("g").v.agg(["sum","count"])
    a=records.to_numpy();rng=np.random.default_rng(seed)
    draws=rng.integers(0,len(a),size=(iterations,len(a)))
    means=a[draws,0].sum(axis=1)/a[draws,1].sum(axis=1)
    return [float(x) for x in np.quantile(means,[.025,.975])]


def learning_checks(frame,columns,version):
    development=frame[frame.split.ne("test")].copy()
    # One observation per patient, with held-out patients in every CV fold.
    patients=development.groupby(["patient_id","split"])[columns].median().reset_index()
    X=patients[columns].to_numpy();y=patients.split.eq("val").to_numpy().astype(int)
    cv=StratifiedKFold(5,shuffle=True,random_state=42)
    domain=[]
    for name,model in (("linear",make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,class_weight="balanced",random_state=42))),
                       ("nonlinear",HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=20,l2_regularization=1.,random_state=42))):
        p=cross_val_predict(model,X,y,cv=cv,method="predict_proba",n_jobs=1)[:,1]
        rng=np.random.default_rng(42);samples=[]
        for _ in range(1000):
            ix=rng.integers(0,len(y),size=len(y))
            if len(np.unique(y[ix]))==2:samples.append(roc_auc_score(y[ix],p[ix]))
        domain.append({"version":version,"model":name,"task":"predict_validation_membership_from_patient_signal_medians",
            "patient_oof_auc":float(roc_auc_score(y,p)),"conditional_bootstrap_auc_ci95":np.quantile(samples,[.025,.975]).tolist(),
            "patients":len(y),"test_used":False,
            "note":"Fixed OOF predictions; CI resamples patients without refitting; AUC near .5 does not prove equal distributions"})
    train=development[development.split.eq("train")];val=development[development.split.eq("val")]
    target=normalized_votes(train)
    ridge=make_pipeline(StandardScaler(),Ridge(alpha=10.))
    ridge.fit(train[columns].to_numpy(),target)
    q=normalized_votes(val)
    fitted=np.maximum(ridge.predict(val[columns].to_numpy()),1e-3);fitted/=fitted.sum(axis=1,keepdims=True)
    prior=np.tile(target.mean(axis=0),(len(val),1))
    def losses(p):return np.where(q>0,q*(np.log(np.maximum(q,1e-12))-np.log(np.maximum(p,1e-12))),0).sum(axis=1)
    result={"version":version,"model":"fixed_soft_target_ridge_alpha10_diagnostic_only","test_used":False,
        "prior_validation":classification_metrics(q,prior,consensus_indices(val.expert_consensus)),
        "ridge_validation":classification_metrics(q,fitted,consensus_indices(val.expert_consensus)),
        "ridge_minus_prior_kl":float((losses(fitted)-losses(prior)).mean()),
        "patient_bootstrap_difference_ci95":bootstrap_mean(losses(fitted)-losses(prior),val.patient_id.to_numpy()),
        "validation_patients":int(val.patient_id.nunique()),"tuning_trials":1,
        "note":"Software learnability probe only; not the Small CNN and not a main model result"}
    # A second, explicitly reported diagnostic head uses a probability-native objective.
    # Both heads are fixed in advance for every split; no test labels enter fitting.
    scaler=StandardScaler().fit(train[columns].to_numpy())
    Xfit=np.column_stack([scaler.transform(train[columns].to_numpy()),np.ones(len(train))])
    Xval=np.column_stack([scaler.transform(val[columns].to_numpy()),np.ones(len(val))])
    penalty=.001
    def objective(flat):
        w=flat.reshape(Xfit.shape[1],6);z=Xfit@w
        loss=(logsumexp(z,axis=1)-(target*z).sum(axis=1)).mean()+penalty*(w[:-1]**2).sum()/2
        gradient=Xfit.T@(softmax(z,axis=1)-target)/len(target)
        gradient[:-1]+=penalty*w[:-1]
        return loss,gradient.ravel()
    optimized=minimize(objective,np.zeros(Xfit.shape[1]*6),method="L-BFGS-B",jac=True,
                       options={"maxiter":150,"gtol":1e-5,"ftol":1e-9})
    linear=softmax(Xval@optimized.x.reshape(Xfit.shape[1],6),axis=1)
    result["second_fixed_softmax_head"]={"l2":penalty,"maxiter":150,"optimizer_success":bool(optimized.success),
        "optimizer_message":str(optimized.message),"iterations":int(optimized.nit),
        "validation":classification_metrics(q,linear,consensus_indices(val.expert_consensus)),
        "softmax_minus_prior_kl":float((losses(linear)-losses(prior)).mean()),
        "patient_bootstrap_difference_ci95":bootstrap_mean(losses(linear)-losses(prior),val.patient_id.to_numpy())}
    result["fixed_heads_total"]=2
    return domain,result


def patient_reference_simulation(frame,columns,iterations=300):
    """Reference sampling variability, NOT a formal permutation p-value after design selection."""
    patients=np.sort(frame.patient_id.unique())
    role=frame.groupby("patient_id").split.first().reindex(patients).map({"train":0,"val":1,"test":2}).to_numpy()
    blocks=[]
    for cls in ("ALL",*CLASS_NAMES):
        d=frame if cls=="ALL" else frame[consensus_indices(frame.expert_consensus)==CLASS_NAMES.index(cls)]
        aggregate=d.groupby("patient_id")[columns].median().reindex(patients)
        blocks.append(aggregate.to_numpy(float))
    def score(assignment):
        values=[]
        for array in blocks:
            parts=[array[(assignment==i)&np.isfinite(array).all(axis=1)] for i in (0,1,2)]
            for a,b in combinations(parts,2):
                if len(a)<2 or len(b)<2:continue
                sd=np.sqrt((a.var(axis=0,ddof=1)+b.var(axis=0,ddof=1))/2)
                smd=np.divide(abs(a.mean(axis=0)-b.mean(axis=0)),sd,out=np.zeros_like(sd),where=sd>1e-12)
                values.extend(smd.tolist())
        return float(np.max(values)),float(np.median(values))
    actual=score(role);rng=np.random.default_rng(42)
    simulations=np.array([score(rng.permutation(role)) for _ in range(iterations)])
    return {"iterations":iterations,"patient_assignment_shuffled_together_across_all_classes":True,
            "actual_max_abs_patient_signal_smd":actual[0],"actual_median_abs_patient_signal_smd":actual[1],
            "random_assignment_max_abs_smd_reference_q025_q50_q975":np.quantile(simulations[:,0],[.025,.5,.975]).tolist(),
            "random_assignment_median_abs_smd_reference_q025_q50_q975":np.quantile(simulations[:,1],[.025,.5,.975]).tolist(),
            "note":"Reference variability under simple patient-random assignment, not a p-value or proof of equivalence; actual design is constrained and nonrandom"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--metadata-only",action="store_true")
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    metadata=pd.read_csv(args.data_root/"train.csv").sort_values("label_id").reset_index(drop=True)
    summaries=[];joints=[];distances=[];duplicates=[];domain=[];probes=[];frames={};certificates=[]
    mappings={"v3":ROOT/"artifacts/hms_shared_split_v3/train_folds.csv","v4":ROOT/"artifacts/hms_shared_split_v4/train_folds.csv"}
    frozen=ROOT/"artifacts/hms_shared_split_v5/train_folds.csv"
    candidate=args.cache/"candidate_v5_mapping.csv"
    if frozen.is_file():mappings["v5"]=frozen
    elif candidate.is_file():mappings["v5_candidate"]=candidate
    feature_cols=[];reference_simulations=[]
    if not args.metadata_only:
        source=json.loads((args.cache/"feature_status.json").read_text())
        assert source["metadata_sha256"]==metadata_hash(metadata)
        assert source["feature_file_sha256"]==file_sha256(args.cache/"window_features.parquet")
        features=pd.read_parquet(args.cache/"window_features.parquet")
        assert len(features)==len(metadata) and not features.label_id.duplicated().any()
        feature_cols=[c for c in features if c not in {"label_id","raw_sha256","normalized_sha256"}]
        (out/"signal_extraction_status.json").write_text(json.dumps(source,indent=2))
    for version,path in mappings.items():
        mapping=pd.read_csv(path)
        assert set(mapping)=={"label_id","fold"} and not mapping.label_id.duplicated().any()
        assert set(mapping.label_id)==set(metadata.label_id)
        frame=enrich(metadata.merge(mapping,on="label_id",validate="one_to_one"))
        assert_split_integrity(frame)
        for key in ("patient_id","eeg_id","spectrogram_id"):assert frame.groupby(key).fold.nunique().max()==1
        if version=="v4":validate_holdout_design(frame)
        if version in {"v5","v5_candidate"}:
            validate_v5(frame)
            pairwise=pairwise_distribution_audit(frame)
            assert pairwise.within_design_tolerance.all()
            pairwise.to_csv(out/"pairwise_design_acceptance.csv",index=False)
        summary,joint=metadata_tables(frame,version);summaries.append(summary);joints.append(joint)
        split_audit(frame).to_csv(out/f"{version}_marginal_audit.csv",index=False)
        patient_coverage_audit(frame).to_csv(out/f"{version}_patient_coverage.csv",index=False)
        distances.append(distance_rows(frame,["votes","agreement","entropy"],version,"annotation"))
        if not args.metadata_only:
            frame=frame.merge(features,on="label_id",validate="one_to_one")
            distances.append(distance_rows(frame,feature_cols,version,"signal"))
            for hash_col in ("raw_sha256","normalized_sha256"):
                grouped=frame.groupby(hash_col).agg(rows=("label_id","size"),patients=("patient_id","nunique"),splits=("split","nunique"),labels=("expert_consensus","nunique"))
                shared=grouped[grouped.splits.gt(1)]
                duplicates.append({"version":version,"hash":hash_col,"duplicate_hash_groups":int(grouped.rows.gt(1).sum()),
                    "cross_patient_groups":int(grouped.patients.gt(1).sum()),"cross_split_groups":len(shared),
                    "cross_split_rows":int(shared.rows.sum()),"cross_split_different_consensus_groups":int(shared.labels.gt(1).sum())})
            d,p=learning_checks(frame,feature_cols,version);domain.extend(d);probes.append(p)
            reference_simulations.append({"version":version,**patient_reference_simulation(frame,feature_cols)})
        frames[version]=frame
        certificates.append({"version":version,"mapping_sha256":file_sha256(path),"rows":len(frame),"patients":int(frame.patient_id.nunique()),
            "id_leakage":False,"test_model_evaluated":False})
        print(f"Completed distribution diagnostics: {version}",flush=True)
    summary=pd.concat(summaries,ignore_index=True);joint=pd.concat(joints,ignore_index=True)
    summary.to_csv(out/"split_summary.csv",index=False)
    joint.to_csv(out/"class_annotation_coverage.csv",index=False)
    pd.concat(distances,ignore_index=True).to_csv(out/"distribution_distances.csv",index=False)
    if duplicates:pd.DataFrame(duplicates).to_csv(out/"exact_window_duplicates.csv",index=False)
    (out/"domain_oof_checks.json").write_text(json.dumps(domain,indent=2))
    (out/"validation_learning_probes.json").write_text(json.dumps(probes,indent=2))
    (out/"patient_reference_simulations.json").write_text(json.dumps(reference_simulations,indent=2))
    (out/"audit_certificate.json").write_text(json.dumps({"date":"2026-12-03","metadata_sha256":metadata_hash(metadata),
        "splits":certificates,"signal_audited":not args.metadata_only,"model_test_evaluated":False,
        "model_selection":"No backbone or split selected using test scores; diagnostic heads fit only train/validation",
        "ks_interpretation":"Descriptive CDF distance only. No IID segment-level p-values are reported because windows cluster by patient.",
        "caution":"Matching marginals or small diagnostic AUC cannot prove equality of all joint distributions or ensure CNN generalization"},indent=2))
    fig,axes=plt.subplots(3,len(frames),figsize=(5*len(frames),11),constrained_layout=True,squeeze=False)
    for k,version in enumerate(frames):
        j=joint[joint.version.eq(version)];f=frames[version]
        for split in ("train","val","test"):
            d=j[j.split.eq(split)].set_index("class").reindex(CLASS_NAMES)
            axes[0,k].plot(CLASS_NAMES,d.fraction,marker="o",label=split)
            axes[1,k].plot(CLASS_NAMES,d.high_votes_fraction,marker="o",label=split)
            lengths=f[f.split.eq(split)].groupby("patient_id").size().sort_values().to_numpy()
            axes[2,k].step(lengths,np.arange(1,len(lengths)+1)/len(lengths),where="post",label=split)
        axes[0,k].set_title(version+": consensus proportions");axes[0,k].set_ylabel("Fraction of segments")
        axes[1,k].set_title("At least 10 expert votes within each class");axes[1,k].set_ylabel("Fraction within class")
        axes[2,k].set_title("Patient record-length ECDF");axes[2,k].set_xscale("log");axes[2,k].set_xlabel("Segments per patient")
        for ax in axes[:,k]:ax.legend();ax.grid(alpha=.2)
    fig.savefig(out/"split_comparison.png",dpi=150);plt.close(fig)
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
