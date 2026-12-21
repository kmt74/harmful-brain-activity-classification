"""Signal, split and notebook checks; deliberately no neural training or backbone init."""
import ast
import base64
import copy
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import zlib

import numpy as np
import pandas as pd
import pytest
import torch
import matplotlib
matplotlib.use("Agg")

from hms_eeg import shared_protocol as shared
from hms_eeg import phase2_support as p2
from hms_eeg import phase2_data as data
from hms_eeg import phase2_models as models
from hms_eeg.constants import VOTE_COLUMNS

ROOT=Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def preserve_protocol():
    previous=copy.deepcopy(shared.PROTOCOL)
    yield
    shared.PROTOCOL.clear();shared.PROTOCOL.update(previous)


def metadata_fixture(patients=60):
    rows=[]
    for patient in range(patients):
        for c,label in enumerate(("Seizure","LPD","GPD","LRDA","GRDA","Other")):
            votes=[0]*6;votes[c]=8;votes[(c+1)%6]=2
            rows.append(dict(label_id=patient*6+c,patient_id=patient,eeg_id=100+patient,
                spectrogram_id=200+patient,eeg_label_offset_seconds=float(c),
                spectrogram_label_offset_seconds=float(c),expert_consensus=label,**dict(zip(VOTE_COLUMNS,votes))))
    return pd.DataFrame(rows)


def test_window_offset_context_and_test_center_are_distinct():
    assert data.eeg_window_bounds(14000,10)==(2000,12000)
    assert data.eeg_window_bounds(14000,None,competition=True)==(2000,12000)
    assert data.eeg_window_bounds(14000,0)==(0,10000)
    for offset in (None,-1,np.nan,40,.001):
        with pytest.raises(ValueError):data.eeg_window_bounds(14000,offset)


def test_raw_montage_interpolation_missing_and_finite():
    t=np.arange(12000)/200
    eeg=pd.DataFrame({c:np.sin(2*np.pi*(2+i/4)*t)*20 for i,c in enumerate(data.EEG_CHANNELS)})
    eeg.loc[2500:2600,"Fp1"]=np.nan;eeg["T3"]=np.nan
    x,quality=data.preprocess_eeg(eeg,10)
    assert x.shape==(16,10000) and np.isfinite(x).all()
    assert "T3" in quality["missing_channels"] and quality["start_sample"]==2000
    assert abs(x).max()<=1024
    x2,_=data.preprocess_eeg(eeg,10)
    np.testing.assert_array_equal(x,x2)
    with pytest.raises(ValueError):data.preprocess_eeg(eeg,20)


def test_morlet_frequency_and_cwt_output():
    t=np.arange(5000)/100
    signal=np.sin(2*np.pi*10*t)[None].astype(np.float32)
    power=data.morlet_power(signal,[5,10,20])
    assert power.shape==(1,3,5000)
    assert power[0,:,1000:4000].mean(1).argmax()==1
    raw=np.tile(np.sin(2*np.pi*10*np.arange(10000)/200),(16,1)).astype(np.float32)
    image=data.cwt_image(raw)
    assert image.shape==(4,64,300) and torch.isfinite(image).all()
    assert abs(float(image.mean()))<.01
    assert torch.equal(image,image.half().float())


def test_cwt_cache_is_before_augmentation_and_key_includes_offset(tmp_path,monkeypatch):
    frame=metadata_fixture(1).iloc[:2].copy();frame["eeg_label_offset_seconds"]=[0.,1.]
    source=tmp_path/"eegs";source.mkdir();(source/"100.parquet").write_bytes(b"stat-fixture")
    protocol=copy.deepcopy(p2.configure_phase2("cwt"));protocol["cwt_cache_dir"]=str(tmp_path/"cache")
    calls=[]
    def compute(self,eeg_id,offset,kind):
        calls.append(offset)
        return torch.full((4,64,300),float(offset)+1),{"feature_cache_hit":False}
    monkeypatch.setattr(data.Phase2EEGDataset,"_compute_input",compute)
    ds=data.Phase2EEGDataset(frame,source,protocol=protocol,training=False)
    a=ds[0]["inputs"];assert len(calls)==1
    assert torch.equal(a,ds[0]["inputs"]) and len(calls)==1
    assert ds[1]["inputs"].mean()==2 and len(calls)==2
    assert len(list((tmp_path/"cache").rglob("*.npy")))==2


def test_one_loss_all_recipes_and_model_free_loader_dispatch(tmp_path):
    for experiment in p2.PHASE2_RECIPES:
        protocol=p2.configure_phase2(experiment)
        assert isinstance(protocol["loss"],str) and protocol["loss"].startswith("KL(")
        assert protocol["early_stopping"]["monitor"]=="val_kl"
        assert protocol["test_fold"] is None
        assert p2.phase2_input_dir(tmp_path,protocol).name==("train_spectrograms" if experiment=="b3_kl_control" else "train_eegs")


def test_nested_mapping_patient_isolation_deterministic_and_inner_coverage():
    frame=metadata_fixture()
    a=p2.nested_patient_mapping(frame);b=p2.nested_patient_mapping(frame.sample(frac=1,random_state=12))
    pd.testing.assert_frame_equal(a,b)
    for fold in range(5):
        outer=a[a.outer_fold.eq(fold)];inner=a[a.outer_fold.ne(fold)]
        assert not set(outer.patient_id)&set(inner.patient_id)
        assert outer[f"inner_for_outer_{fold}"].eq(-1).all()
        assert set(inner[f"inner_for_outer_{fold}"])==set(range(10))
        assert inner.groupby("patient_id")[f"inner_for_outer_{fold}"].nunique().max()==1


def test_cross_validation_orchestration_excludes_outer_from_every_fit(tmp_path,monkeypatch):
    frame=metadata_fixture();p2.configure_phase2("squeezeformer",epochs=1)
    calls=[]
    class SoftwareOnlyObject:
        def parameters(self):return iter([torch.tensor(0.)])
    def train(fit,root,output,**kwargs):
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        calls.append((set(fit.patient_id),kwargs.get("stage","development"),copy.deepcopy(shared.PROTOCOL)))
        return SoftwareOnlyObject(),{"best_epoch":1,"model_signature":"software-fixture"}
    def pred(model,loader,device):
        out=loader[["label_id"]].copy();out[list(VOTE_COLUMNS)]=p2.normalized_votes(loader)
        return out
    monkeypatch.setattr(p2,"phase2_train",train)
    monkeypatch.setattr(p2,"v7_loader",lambda frame,*a,**k:frame)
    monkeypatch.setattr(p2,"predict",pred)
    original_report=p2.phase2_prediction_report
    monkeypatch.setattr(p2,"phase2_prediction_report",lambda *a,**k:original_report(*a,**{**k,"bootstrap_samples":10}))
    assert p2.phase2_cross_validate(frame,tmp_path,tmp_path/"cv")
    mapping=p2.nested_patient_mapping(frame)
    assert len(calls)==10
    for fit,stage,protocol in calls:
        held=set(mapping.loc[mapping.outer_fold.eq(protocol["outer_fold"]),"patient_id"])
        assert not fit&held
        assert protocol["evaluation_scope"]=="outer_train_only_not_submission"
    out=pd.read_csv(tmp_path/"cv/predictions_oof.csv")
    assert len(out)==len(frame) and not out.label_id.duplicated().any()
    shutil.copytree(tmp_path/"cv",tmp_path/"cv_second")
    compared=p2.compare_oof_runs(frame,[tmp_path/"cv",tmp_path/"cv_second"],tmp_path/"oof_comparison",bootstrap_samples=10)
    assert len(compared)==2 and abs(compared.kl.max())<1e-6


def test_compare_aligns_ids_and_rejects_full_and_wrong_split(tmp_path):
    frame=metadata_fixture(12);frame["fold"]=frame.patient_id%10
    protocol=copy.deepcopy(p2.configure_phase2("b3_kl_control"))
    val=frame[frame.fold.eq(1)];paths=[]
    for i in range(2):
        folder=tmp_path/f"dev{i}";folder.mkdir();paths.append(folder)
        q=p2.normalized_votes(val);pred=val[["label_id"]].copy()
        pred[list(VOTE_COLUMNS)]=.8*q+.2/6
        pred.sample(frac=1,random_state=i).to_csv(folder/"predictions_val.csv",index=False)
        config={"stage":"development","completed":True,"model_name":"software-fixture","protocol":protocol,
            "metadata_sha256":shared.metadata_hash(frame),"split_sha256":shared.fold_mapping_hash(frame),
            "parameters":0,"elapsed_seconds":0,"best_epoch":1,"seed":42}
        shared.atomic_json(folder/"config.json",config)
    table=p2.compare_development_runs(frame,paths,tmp_path/"report",bootstrap_samples=10)
    assert len(table)==2 and table.kl.max()<.2
    scope=json.loads((tmp_path/"report/comparison_scope.json").read_text())
    assert scope["weights"].startswith("fixed_equal")
    config["stage"]="final";shared.atomic_json(paths[1]/"config.json",config)
    with pytest.raises(ValueError,match="development"):p2.compare_development_runs(frame,paths,tmp_path/"bad",bootstrap_samples=10)


def test_generated_notebooks_visible_runtime_kl_same_split_and_upload_budget():
    builder=runpy.run_path(str(ROOT/"scripts/build_phase2_notebooks.py"))
    common=None
    for name,experiment,member,mode in builder["BOOKS"]:
        book=json.loads((ROOT/"notebooks"/name).read_text(encoding="utf-8"))
        assert len(book["cells"])>=50
        assert max(builder["verify_source_budget"](book,name).values())<900000
        runtime="\n".join("".join(c["source"]) for c in book["cells"] if "runtime" in c["metadata"].get("tags",[]))
        common=runtime if common is None else common
        assert runtime==common and "def configure_phase2" in runtime and "def _train_common_impl" in runtime
        assert "exec(compile" not in runtime
        config=next(c for c in book["cells"] if "configuration" in c["metadata"].get("tags",[]))
        assert f"MODE = {mode!r}" in "".join(config["source"])
        assets=next(c for c in book["cells"] if "official-assets" in c["metadata"].get("tags",[]))
        tree=ast.parse("".join(assets["source"]))
        assignments={n.targets[0].id:ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
        assert assignments["OFFICIAL_SHA256"]=="097411c9163abb124ac8257d9955e3c895ba97d469c08ade2f1d84f6f082eb0c"
        ready=json.loads(zlib.decompress(base64.b64decode(assignments["SUBMISSION_NOTEBOOK_ZLIB"])))
        assert max(builder["verify_source_budget"](ready,name+"-ready").values())<900000
        for c in book["cells"]+ready["cells"]:
            if c["cell_type"]=="code":compile("".join(c["source"]),name,"exec")
        assert "phase2_prediction_report" in runtime and "train_common" in runtime


def test_forward_geometry_with_software_adapters_no_neural_initialization():
    """Exercise real forward reshapes/pooling/position code, no learned backbone."""
    class ImageFixture:
        def embedding(self,x):return x.repeat(1,3,1)[...,::10]
        class Backbone:
            def forward_features(self,x):
                assert x.shape[1:]==(3,160,512)
                return x[...,::16,::16]
        backbone=Backbone()
        def dropout(self,x):return x
        def classifier(self,x):return torch.cat((x,x),dim=1)
    class SequenceFixture:
        def encoder(self,x):return x.repeat(1,8,1)[...,::64]
        blocks=[lambda x:x]*4
        def head(self,x):
            assert x.shape[1]==256
            return x[:,:6]
    for batch in (1,2):
        x=torch.linspace(-1,1,batch*16*10000).reshape(batch,16,10000)
        out=models.EEGToImageB3.forward(ImageFixture(),x)
        sequence=models.CNNSqueezeformer.forward(SequenceFixture(),x)
        assert out.shape==sequence.shape==(batch,6)
        assert torch.isfinite(out).all() and torch.isfinite(sequence).all()


def test_eda_metadata_is_full_but_quality_sample_scope_is_explicit(tmp_path):
    frame=metadata_fixture(12);frame["split"]=np.where(frame.patient_id%10==1,"val","train")
    p2.configure_phase2("b3_kl_control")
    table=p2.phase2_eda(frame,tmp_path,tmp_path/"eda",scan_raw=False)
    assert len(table)==12
    assert (tmp_path/"eda/metadata_eda.png").is_file()
    inventory=json.loads((tmp_path/"eda/data_inventory.json").read_text())
    assert inventory["rows"]==len(frame) and not inventory["quality_scan_requested"]
    assert not (tmp_path/"eda/raw_quality_scope.json").exists()


def test_submit_uses_dynamic_ids_without_train_labels_or_neural_fit(tmp_path,monkeypatch):
    protocol=copy.deepcopy(p2.configure_phase2("squeezeformer",runtime_sha256="fixture"))
    run=tmp_path/"full";run.mkdir()
    class InferenceSoftwareFixture:
        def __str__(self):return "software-inference-sentinel"
        def to(self,device):return self
        def eval(self):return self
        def load_state_dict(self,state,strict):assert state=={"software":True} and strict
        def __call__(self,inputs):return torch.zeros(len(inputs),6)
    config={"completed":True,"stage":"final","training_scope":"all_labeled_rows","train_rows":106800,
        "labeled_rows":106800,"protocol":protocol,"model_name":"cnn_squeezeformer",
        "model_signature":hashlib.sha256(str(InferenceSoftwareFixture()).encode()).hexdigest()}
    shared.atomic_json(run/"config.json",config);torch.save({"software":True},run/"final.pt")
    shared.write_artifact_manifest(run)
    monkeypatch.setattr(p2,"build_competition_model",lambda *a,**kw:InferenceSoftwareFixture())
    monkeypatch.setattr(p2,"v7_loader",lambda *a,**kw:[{"inputs":torch.zeros(3,1),"eeg_id":torch.tensor([31,12,90])}])
    metadata=pd.DataFrame({"eeg_id":[12,90,31]})
    out=p2.phase2_submit([run],metadata,tmp_path,tmp_path/"submission.csv",runtime_sha256="fixture")
    assert out.eeg_id.tolist()==[12,90,31] and len(out)==3
    evidence=json.loads((tmp_path/"submission_manifest.json").read_text())
    assert evidence["test_labels_used"] is False
    with pytest.raises(ValueError,match="runtime"):p2.phase2_submit([run],metadata,tmp_path,tmp_path/"bad.csv",runtime_sha256="wrong")
