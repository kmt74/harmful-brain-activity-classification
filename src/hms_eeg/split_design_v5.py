"""Declared metadata-only v5 design, before fitting or inspecting any model score.

Fix v4's class-conditional annotation and patient-record-length imbalance. Window
signal audits are descriptive only; no disease-model test performance enters selection.
"""
import numpy as np
import pandas as pd

from .constants import VOTE_COLUMNS
from .targets import normalized_votes,consensus_indices
from .split_design import patient_design_features,holdout_bounds

DESIGN_V5={"holdout_fraction":.1,"class_mass_relative_tolerance":.02,
    "holdout_row_relative_tolerance":.005,
    "class_patient_relative_tolerance":.4,"max_patient_class_share":.35,
    "patient_length_bins":[0,8,19,47,100,250,1000000000],"patient_stratum_relative_tolerance":.25,
    "class_conditional_annotation_abs_tolerance":.02,
    "class_conditional_soft_target_abs_tolerance":.025,
    "mean_agreement_abs_tolerance":.005,
    "target_effective_patients_per_class":10.,"solver_time_limit_seconds":240,
    "solver_strategy":"sequential-holdout-MILP;metadata-warm-start;first-feasible;no-model-scores"}


def design_system(frame,design=None):
    design=DESIGN_V5 if design is None else design
    patients,group,hard,features=patient_design_features(frame)
    low,high,cap=holdout_bounds(features,design)
    row_target=features[:,0].sum()*design["holdout_fraction"]
    low[0]=row_target*(1-design["holdout_row_relative_tolerance"])
    high[0]=row_target*(1+design["holdout_row_relative_tolerance"])
    y=consensus_indices(frame.expert_consensus)
    q=normalized_votes(frame);votes=frame[list(VOTE_COLUMNS)].sum(axis=1).to_numpy()
    agreement=q.max(axis=1)
    annotation=np.column_stack([votes>=10,agreement<.6,(agreement>=.6)&(agreement<.9),agreement>=.9])
    annotation=np.column_stack([annotation,q])
    joint=np.zeros((len(patients),6,annotation.shape[1]))
    np.add.at(joint,(group,y),annotation)
    matrices=[features];lower=list(low);upper=list(high);names=[f"v4_marginal_{j}" for j in range(features.shape[1])]
    agreement_sum=np.zeros(len(patients));np.add.at(agreement_sum,group,agreement)
    for direction in (-1,1):
        vector=agreement_sum-(agreement.mean()+direction*design["mean_agreement_abs_tolerance"])*features[:,0]
        matrices.append(vector[:,None]);lower.append(0. if direction<0 else -np.inf);upper.append(np.inf if direction<0 else 0.)
        names.append(f"agreement_mean_{direction}")
    lengths=features[:,0]
    for lo,hi in zip(design["patient_length_bins"][:-1],design["patient_length_bins"][1:]):
        s=((lengths>lo)&(lengths<=hi)).astype(float)
        target=s.sum()*.1;t=design["patient_stratum_relative_tolerance"]
        matrices.append(s[:,None]);lower.append(max(0.,np.floor(target*(1-t))));upper.append(np.ceil(target*(1+t)))
        names.append(f"patients_rows_{lo}_{hi}")
    hard_total=hard.sum(axis=0)
    for k in range(6):
        for j in range(annotation.shape[1]):
            proportion=joint[:,k,j].sum()/hard_total[k]
            tol=design["class_conditional_annotation_abs_tolerance"] if j<4 else design["class_conditional_soft_target_abs_tolerance"]
            matrices.extend([(joint[:,k,j]-(proportion-tol)*hard[:,k])[:,None],
                             (joint[:,k,j]-(proportion+tol)*hard[:,k])[:,None]])
            lower.extend([0.,-np.inf]);upper.extend([np.inf,0.])
            names.extend([f"class_{k}_annotation_{j}_lower",f"class_{k}_annotation_{j}_upper"])
        # Sum of squared patient class-counts is linear in patient membership.
        # Upper bound based on the minimum class total guarantees Kish effective N.
        minimum=np.ceil(low[2+k]-1e-9)
        desired=min(design["target_effective_patients_per_class"],max(1.,features[:,8+k].sum()*.1/2))
        matrices.append((hard[:,k]**2)[:,None]);lower.append(0.);upper.append(minimum**2/desired)
        names.append(f"class_{k}_squared_patient_mass")
    return patients,hard,np.column_stack(matrices),np.array(lower),np.array(upper),cap,names


def constrained_v5_folds(frame,*,seed=42,design=None,preferred_folds=None,solver_backend="scipy",log_prefix=None):
    from scipy.optimize import Bounds,LinearConstraint,milp
    from scipy.sparse import coo_matrix
    from sklearn.model_selection import StratifiedGroupKFold
    design=DESIGN_V5 if design is None else design
    patients,hard,features,low,high,cap,names=design_system(frame,design)
    order=np.random.default_rng(seed).permutation(len(patients))
    patients,hard,features=patients[order],hard[order],features[order]
    n=len(patients)
    allowed=(hard<=cap[None,:]+1e-9).all(axis=1)
    scales=np.maximum(np.max(abs(features),axis=0),1.)
    matrix=coo_matrix((features/scales).T).tocsc()
    membership=np.full(n,2)
    rng=np.random.default_rng(seed)
    for part in (0,1):
        # Random costs choose among metadata-feasible memberships without inspecting
        # test scores or signal features; exact mapping is frozen after independent QA.
        costs=rng.uniform(-1,1,n)
        if preferred_folds is not None:
            preferred=pd.Series(preferred_folds.to_numpy(),index=frame.patient_id).groupby(level=0).first().reindex(patients).to_numpy()
            preferred=np.where(preferred==0,0,np.where(preferred==1,1,2))
            costs=np.where(preferred==part,-1.,1.)+costs*.001
        if solver_backend=="highspy":
            import highspy
            h=highspy.Highs()
            for key,value in (("time_limit",float(design["solver_time_limit_seconds"])),("threads",4),
                              ("random_seed",seed),("mip_heuristic_effort",.05),("mip_max_start_nodes",100),
                              ("mip_max_improving_sols",1),("log_to_console",False)):
                h.setOptionValue(key,value)
            if log_prefix is not None:h.setOptionValue("log_file",str(log_prefix)+f"_holdout{part}.log")
            lp=highspy.HighsLp();lp.num_col_=n;lp.num_row_=matrix.shape[0]
            lp.col_cost_=costs;lp.col_lower_=np.zeros(n);lp.col_upper_=allowed.astype(float)
            lp.row_lower_=low/scales;lp.row_upper_=high/scales
            lp.a_matrix_.format_=highspy.MatrixFormat.kColwise
            lp.a_matrix_.start_=matrix.indptr.astype(np.int32);lp.a_matrix_.index_=matrix.indices.astype(np.int32);lp.a_matrix_.value_=matrix.data
            lp.integrality_=[highspy.HighsVarType.kInteger]*n
            h.passModel(lp)
            if preferred_folds is not None:h.setSolution(n,np.arange(n,dtype=np.int32),(preferred==part).astype(float))
            print(f"Solving metadata-only holdout {part} with HiGHS {h.version()}",flush=True)
            h.run();info=h.getInfo();solution=h.getSolution()
            if info.primal_solution_status!=highspy.kSolutionStatusFeasible:
                raise ValueError(f"No v5 holdout {part} solution: {h.modelStatusToString(h.getModelStatus())}")
            values=np.array(solution.col_value)
            print(f"Metadata holdout {part} feasible",flush=True)
        else:
            solved=milp(costs,integrality=np.ones(n),bounds=Bounds(np.zeros(n),allowed.astype(float)),
                constraints=LinearConstraint(matrix,low/scales,high/scales),
                options={"time_limit":design["solver_time_limit_seconds"],"mip_rel_gap":1.})
            if solved.x is None:
                raise ValueError(f"No v5 holdout {part} solution under declared constraints: {solved.message}")
            values=solved.x
        z=np.rint(values).astype(int)
        if np.max(abs(z-values))>1e-5:raise ValueError("Nonintegral solution")
        totals=features[z>0].sum(axis=0)
        if (totals<low-1e-4).any() or (totals>high+1e-4).any():raise ValueError("Rounded solution violates raw metadata constraints")
        membership[z>0]=part;allowed[z>0]=False
        if log_prefix is not None:
            np.save(str(log_prefix)+f"_partial_membership{part}.npy",np.column_stack([patients,membership]))
    folds=frame.patient_id.map(dict(zip(patients,membership))).to_numpy()
    train_ix=np.flatnonzero(folds==2);train=frame.iloc[train_ix]
    for k,(_,ix) in enumerate(StratifiedGroupKFold(8,shuffle=True,random_state=seed).split(train,consensus_indices(train.expert_consensus),train.patient_id)):
        folds[train_ix[ix]]=k+2
    validate_v5(frame.assign(fold=folds),design=design)
    return folds


def validate_v5(frame,*,design=None):
    patients,_,features,low,high,_,names=design_system(frame,design)
    grouped=frame.groupby("patient_id").fold.agg(["first","nunique"]).reindex(patients)
    if grouped["nunique"].gt(1).any():raise ValueError("Patient leakage")
    for part in (0,1):
        actual=features[grouped["first"].eq(part).to_numpy()].sum(axis=0)
        violations=(actual<low-1e-4)|(actual>high+1e-4)
        if violations.any():raise ValueError(f"Holdout {part} violates {np.array(names)[violations].tolist()}")


def pairwise_distribution_audit(frame):
    """Independent measured ranges across all three roles; this is not a test of equality."""
    from itertools import combinations
    q=normalized_votes(frame);y=consensus_indices(frame.expert_consensus)
    votes=frame[list(VOTE_COLUMNS)].sum(axis=1).to_numpy()
    agreement=q.max(axis=1)
    part=np.where(frame.fold.eq(0),"test",np.where(frame.fold.eq(1),"val","train"))
    summaries={}
    for role in ("train","val","test"):
        mask=part==role;class_counts=np.bincount(y[mask],minlength=6)
        rows={"hard":class_counts/mask.sum(),"soft":q[mask].mean(axis=0),
              "mean_agreement":np.array([agreement[mask].mean()])}
        for c in range(6):
            selected=mask&(y==c)
            rows[f"class_{c}_high_votes"]=np.array([(votes[selected]>=10).mean()])
            rows[f"class_{c}_agreement_strata"]=np.array([(agreement[selected]<.6).mean(),((agreement[selected]>=.6)&(agreement[selected]<.9)).mean(),(agreement[selected]>=.9).mean()])
            rows[f"class_{c}_soft"]=q[selected].mean(axis=0)
        summaries[role]=rows
    results=[]
    for a,b in combinations(summaries,2):
        for stat in summaries[a]:
            gap=float(np.abs(summaries[a][stat]-summaries[b][stat]).max())
            if stat in {"hard","soft"}:limit=.011
            elif stat=="mean_agreement":limit=.01
            elif stat.endswith("_soft"):limit=.05
            else:limit=.04
            results.append({"comparison":f"{a}_vs_{b}","statistic":stat,"max_gap_pp":100*gap,
                            "design_limit_pp":100*limit,"within_design_tolerance":gap<=limit+1e-6})
    return pd.DataFrame(results)
