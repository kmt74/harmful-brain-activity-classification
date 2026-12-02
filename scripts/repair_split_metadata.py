"""Bounded patient-swap search for a metadata-feasible design; never sees signal/model scores."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.split_design_v5 import design_system,validate_v5,pairwise_distribution_audit
from hms_eeg.targets import consensus_indices


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--initial",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(exist_ok=True,parents=True)
    f=pd.read_csv(args.data_root/"train.csv").sort_values("label_id").reset_index(drop=True)
    initial=pd.read_csv(args.initial)
    joined=f.merge(initial,on="label_id",validate="one_to_one")
    patients,hard,x,lo,hi,cap,names=design_system(f)
    original=joined.groupby("patient_id").fold.first().reindex(patients).to_numpy()
    membership=np.where(original==0,0,np.where(original==1,1,2))
    allowed=(hard<=cap[None,:]+1e-9).all(axis=1)
    typical=np.maximum(abs(x).sum(axis=0)*.1,1.)
    finite=np.isfinite(lo)&np.isfinite(hi)
    scales=np.where(finite,np.maximum((hi-lo)/2,1.),typical*.01)
    lower=lo/scales;upper=hi/scales;z=x/scales
    selected=[np.flatnonzero(membership==i) for i in (0,1,2)]
    sums=np.array([z[selected[0]].sum(axis=0),z[selected[1]].sum(axis=0)])
    def violation(v):return (np.maximum(lower-v,0.)**2+np.maximum(v-upper,0.)**2).sum(axis=-1)
    score=violation(sums).sum();best=score;best_membership=membership.copy();rng=np.random.default_rng(42);start=time.monotonic()
    for step in range(30000):
        if time.monotonic()-start>90:break
        a=step%2;b=2 if step%5 else 1-a
        left=selected[a];right=selected[b]
        li=rng.integers(0,len(left),size=128);ri=rng.integers(0,len(right),size=128)
        p=left[li];q=right[ri];valid=allowed[q]
        if b<2:valid &= allowed[p]
        delta=z[q]-z[p]
        candidate=sums[a]+delta
        costs=violation(candidate)-violation(sums[a])
        if b<2:costs+=violation(sums[b]-delta)-violation(sums[b])
        costs[~valid]=np.inf
        # Cyclic annealing may choose a temporarily worse metadata swap; pure greedy
        # selection gets stuck when patient coverage and class row counts must move together.
        temperature=2.*(1-(step%6000)/6000)**3+.001
        best_cost=np.min(costs)
        weights=np.exp(-np.minimum((costs-best_cost)/temperature,700)) if np.isfinite(best_cost) else np.zeros(len(costs))
        weights[~np.isfinite(costs)]=0
        if not weights.sum():continue
        choice=int(rng.choice(len(costs),p=weights/weights.sum()));change=costs[choice]
        if np.isfinite(change) and (change<0 or rng.random()<np.exp(-change/temperature)):
            i,j=int(li[choice]),int(ri[choice]);p,q=int(p[choice]),int(q[choice])
            sums[a]+=delta[choice]
            if b<2:sums[b]-=delta[choice]
            selected[a][i]=q;selected[b][j]=p;membership[p]=b;membership[q]=a
            score+=change
            if score<best:best=score;best_membership=membership.copy()
        if step%2000==0:print(json.dumps({"step":step,"violation_objective":float(score),"best":float(best),"seconds":round(time.monotonic()-start)}),flush=True)
        if (sums>=lower-1e-8).all() and (sums<=upper+1e-8).all():
            folds=f.patient_id.map(dict(zip(patients,membership))).to_numpy()
            train_ix=np.flatnonzero(folds==2);train=f.iloc[train_ix]
            for k,(_,ix) in enumerate(StratifiedGroupKFold(8,shuffle=True,random_state=42).split(train,consensus_indices(train.expert_consensus),train.patient_id)):
                folds[train_ix[ix]]=k+2
            validate_v5(f.assign(fold=folds));audit=pairwise_distribution_audit(f.assign(fold=folds))
            assert audit.within_design_tolerance.all()
            f[["label_id"]].assign(fold=folds).to_csv(args.output/"swap_feasible_mapping.csv",index=False,lineterminator="\n")
            print("PASS feasible patient-swap mapping",flush=True);return
    preferred=f.patient_id.map(dict(zip(patients,best_membership))).to_numpy()
    f[["label_id"]].assign(fold=preferred).to_csv(args.output/"swap_nearest_unvalidated_mapping.csv",index=False,lineterminator="\n")
    raw_sums=np.array([x[best_membership==i].sum(axis=0) for i in (0,1)])
    failures=[]
    for part in (0,1):
        for j in np.flatnonzero((raw_sums[part]<lo-1e-4)|(raw_sums[part]>hi+1e-4)):
            failures.append({"part":part,"constraint":names[j],"actual":float(raw_sums[part,j]),"lower":float(lo[j]),"upper":float(hi[j])})
    print(json.dumps({"status":"not_found_within_budget","best_metadata_violation":float(best),"violations":failures}),flush=True)


if __name__=="__main__":main()
