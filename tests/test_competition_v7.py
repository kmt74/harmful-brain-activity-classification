"""V7 boundary/feature/submission tests. No backbone construction or training."""
import copy
import ast
import base64
import hashlib
import json
import os
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from hms_eeg import shared_protocol as shared
from hms_eeg.competition_support import (stage_rows, mask_spectrogram, competition_input,
                                         check_submission, mean_submission, V7SpectrogramDataset)
from hms_eeg.constants import VOTE_COLUMNS
from hms_eeg import competition_support as support
from hms_eeg.notebook_support import notebook_logging


def embedded_ready(book):
    payload="".join(next(c for c in book["cells"] if "official-split" in c["metadata"].get("tags",[]))["source"])
    packed=ast.literal_eval(next(n.value for n in ast.walk(ast.parse(payload)) if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=="SUBMISSION_NOTEBOOK_ZLIB" for t in n.targets)))
    return json.loads(zlib.decompress(base64.b64decode(packed)).decode("utf-8"))


def tagged_source(book, tag):
    return "\n\n".join("".join(c["source"]) for c in book["cells"] if tag in c["metadata"].get("tags",[]))


@pytest.fixture
def v7(monkeypatch):
    monkeypatch.setattr(shared, "PROTOCOL", copy.deepcopy(shared.LEGACY_PROTOCOL_V5))
    shared.use_protocol_v7()
    return shared.PROTOCOL


def tiny_metadata():
    rows = []
    for patient in range(30):
        for cls, name in enumerate(("Seizure", "LPD", "GPD", "LRDA", "GRDA", "Other")):
            votes = np.zeros(6, dtype=int); votes[cls] = 8; votes[(cls + 1) % 6] = 2
            rows.append({"label_id": patient * 6 + cls, "patient_id": patient, "eeg_id": patient + 10,
                "spectrogram_id": patient + 1000, "spectrogram_label_offset_seconds": cls * 2,
                "expert_consensus": name, **dict(zip(VOTE_COLUMNS, votes.tolist()))})
    frame = pd.DataFrame(rows)
    mapping = frame[["label_id"]].assign(fold=np.repeat(np.arange(30) % 10, 6))
    return frame, mapping


def test_full_scope_uses_every_label_and_development_keeps_patients_apart(v7, tmp_path):
    metadata, mapping = tiny_metadata()
    source = tmp_path / "map.csv"; mapping.to_csv(source, index=False)
    frame, manifest = shared.freeze_or_load_split(metadata, tmp_path / "split", create=True, existing_folds=source)
    assert set(frame.split) == {"train", "val"} and "test" not in set(frame.split)
    train, val = stage_rows(frame, "development")
    full, nothing = stage_rows(frame, "final")
    assert len(train) == 162 and len(val) == 18 and len(full) == 180 and nothing is None
    assert set(train.patient_id).isdisjoint(val.patient_id)
    assert set(full.label_id) == set(metadata.label_id)
    assert set(frame.loc[frame.fold.eq(0), "label_id"]).issubset(train.label_id)
    assert manifest["protocol"]["final_fit_scope"].startswith("all_labeled_rows")
    with pytest.raises(ValueError, match="no internal test"):
        shared.evaluate_test_once(None, frame, tmp_path, tmp_path, unlock=True)


def test_compact_split_restores_identical_csv_even_when_metadata_are_shuffled(v7,tmp_path):
    metadata,mapping=tiny_metadata()
    source=tmp_path/"mapping.csv";mapping.to_csv(source,index=False)
    frame,manifest=shared.freeze_or_load_split(metadata,tmp_path/"frozen",create=True,existing_folds=source)
    original=(tmp_path/"frozen/train_folds.csv").read_bytes()
    folds=frame.sort_values("label_id").fold.to_numpy(dtype=np.uint8).tobytes()
    packed=base64.b64encode(zlib.compress(folds)).decode()
    shared.restore_official_fold_vector(tmp_path/"restored",packed,manifest,manifest["fold_sha256"],metadata.sample(frac=1,random_state=5))
    assert (tmp_path/"restored/train_folds.csv").read_bytes()==original
    bad=bytes([(folds[0]+1)%10])+folds[1:]
    with pytest.raises(ValueError,match="reconstructed checksum"):
        shared.restore_official_fold_vector(tmp_path/"restored",base64.b64encode(zlib.compress(bad)),manifest,manifest["fold_sha256"],metadata)
    with pytest.raises(ValueError,match="vector length"):
        shared.restore_official_fold_vector(tmp_path/"restored",base64.b64encode(zlib.compress(folds[:-1])),manifest,manifest["fold_sha256"],metadata)
    changed=metadata.copy();changed.loc[0,"other_vote"]+=1
    with pytest.raises(ValueError,match="metadata mismatch"):
        shared.restore_official_fold_vector(tmp_path/"restored",packed,manifest,manifest["fold_sha256"],changed)
    assert (tmp_path/"restored/train_folds.csv").read_bytes()==original


def fake_spectrogram():
    rng = np.random.default_rng(3)
    data = {"time": np.arange(1, 601, 2)}
    for region in ("LL", "RL", "LP", "RP"):
        for hz in np.linspace(.59, 19.92, 100):
            data[f"{region}_{hz:.2f}"] = rng.lognormal(size=300).astype(np.float32)
    return pd.DataFrame(data)


def test_multiscale_is_finite_preserves_full_view_and_can_be_four_channels():
    spec = fake_spectrogram()
    spec.iloc[148:151, 1:] = np.nan
    a = competition_input(spec, 0, "full")
    b = competition_input(spec, 0, "full_plus_center")
    assert a.shape == (4, 100, 300) and b.shape == (8, 100, 300)
    assert torch.equal(a, b[:4]) and torch.isfinite(b).all()
    with pytest.raises(ValueError, match="representation"):
        competition_input(spec, 0, "typo")


def test_mask_does_not_mutate_input_and_zero_probability_is_identity():
    x = torch.ones(8, 100, 300)
    assert torch.equal(mask_spectrogram(x, probability=0), x)
    torch.manual_seed(4)
    y = mask_spectrogram(x, probability=1)
    assert (y == 0).any() and torch.equal(x, torch.ones_like(x))
    assert torch.equal(y[0], y[7])


def test_validation_and_competition_have_identical_unaugmented_views(v7, tmp_path):
    fake_spectrogram().to_parquet(tmp_path / "1000.parquet", index=False)
    metadata, _ = tiny_metadata(); row = metadata.iloc[:1]
    ds = V7SpectrogramDataset(row, tmp_path, protocol=v7, training=False)
    test = row[["eeg_id", "spectrogram_id"]].copy()
    held = V7SpectrogramDataset(test, tmp_path, protocol=v7, training=False, competition=True)
    assert torch.equal(ds[0]["inputs"], held[0]["inputs"])
    assert torch.equal(ds[0]["inputs"], ds[0]["inputs"])


def test_sample_failure_reports_ids_offset_and_preserves_original_error(v7,tmp_path):
    metadata,_=tiny_metadata()
    ds=V7SpectrogramDataset(metadata.iloc[:1],tmp_path,protocol=v7,training=False)
    with pytest.raises(RuntimeError,match="label_id=0.*eeg_id=10.*spectrogram_id=1000.*offset=0") as error:
        ds[0]
    assert isinstance(error.value.__cause__,FileNotFoundError)


def probability_frame(ids, p):
    result = pd.DataFrame(p, columns=VOTE_COLUMNS)
    result.insert(0, "eeg_id", ids)
    return result


def test_submission_aligns_by_id_and_ensemble_uses_probabilities():
    a = probability_frame([9, 7], np.array([[.5, .1, .1, .1, .1, .1], [.1, .5, .1, .1, .1, .1]]))
    b = probability_frame([7, 9], np.full((2, 6), 1 / 6))
    result = mean_submission([a, b], [7, 9], weights=[.75, .25])
    assert result.eeg_id.tolist() == [7, 9]
    np.testing.assert_allclose(result.iloc[0, 1:].to_numpy(dtype=float), .75 * a.iloc[1, 1:].to_numpy(dtype=float) + .25 / 6)
    with pytest.raises(ValueError, match="Missing/extra"):
        check_submission(a, [7, 9, 12])
    bad = a.copy(); bad.loc[0, VOTE_COLUMNS[0]] = np.nan
    with pytest.raises(ValueError, match="probabilities"):
        check_submission(bad, [7, 9])
    with pytest.raises(ValueError, match="weights"):
        mean_submission([a], [7, 9], weights=[-1])


def test_full_loader_has_no_validation_and_drops_no_rows(v7, tmp_path):
    metadata, mapping = tiny_metadata()
    frame = metadata.assign(fold=mapping.fold)
    full, val = shared.create_loaders(frame, tmp_path, stage="final", num_workers=0)
    assert len(full.dataset) == len(frame) and val is None and full.drop_last is False
    dev, val = shared.create_loaders(frame, tmp_path, stage="development", num_workers=0)
    assert len(dev.dataset) + len(val.dataset) == len(frame)
    assert dev.dataset.training and not val.dataset.training


@pytest.mark.parametrize("ready_offline", [False, True])
def test_hidden_submit_uses_current_metadata_not_one_row_public_template(v7, tmp_path, monkeypatch, ready_offline):
    """Fixed logits test plumbing, not a trained/instantiated neural network."""
    class LiteralLogits:
        def __str__(self): return "software-fixture-literal-logits-only"
        def to(self, _): return self
        def eval(self): return self
        def load_state_dict(self, _, strict=True): return None
        def __call__(self, x): return torch.arange(6, dtype=torch.float32).repeat(len(x), 1)

    called = []
    def literal_factory(name, protocol, *, pretrained):
        called.append(pretrained)
        return LiteralLogits()
    monkeypatch.setattr(support, "build_competition_model", literal_factory)
    monkeypatch.setattr(support, "v7_loader", lambda *a, **k: [
        {"inputs": torch.zeros(2, 8, 2, 2), "eeg_id": torch.tensor([9, 7])},
        {"inputs": torch.zeros(1, 8, 2, 2), "eeg_id": torch.tensor([11])}])
    run = tmp_path / "full"; run.mkdir()
    cfg = {"stage": "final", "completed": True, "training_scope": "all_labeled_rows",
        "train_rows": 106800, "labeled_rows": 106800, "model_name": "small_cnn", "protocol": v7,
        "model_signature": hashlib.sha256(str(LiteralLogits()).encode()).hexdigest(), "best_epoch": 2,
        "software_test_only": True}
    (run / "config.json").write_text(json.dumps(cfg))
    torch.save({}, run / "final.pt")  # Empty software-fixture state, not model weights.
    (run / "artifact_manifest.json").write_text(json.dumps({"files": {name: {
        "sha256": shared.file_sha256(run / name)} for name in ("config.json", "final.pt")}}))
    data = tmp_path / "input"; data.mkdir()
    pd.DataFrame({"eeg_id": [7, 11, 9], "spectrogram_id": [1, 2, 3]}).to_csv(data / "test.csv", index=False)
    probability_frame([9], np.full((1, 6), 1 / 6)).to_csv(data / "sample_submission.csv", index=False)
    out = tmp_path / "output"; out.mkdir()
    source = (Path(__file__).resolve().parents[1] / "scripts/build_competition_notebooks.py").read_text(encoding="utf-8")
    workflow = ast.literal_eval(next(n.value for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "WORKFLOW" for t in n.targets)))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0"); monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
    env = {"MODE": "submit", "DATA_ROOT": data, "OUT_DIR": out, "MODEL_NAME": "small_cnn",
        "FULL_RUN_DIRS": [run], "REQUIRE_GPU": False, "NUM_WORKERS": 0, "ENSEMBLE_WEIGHTS": None,
        "OFFLINE_WHEEL_DIR": None, "SUBMISSION_PATH": tmp_path / "submission.csv", "Path": Path,
        "pd": pd, "np": np, "torch": torch, "json": json, "os": os,
        "submit_full_runs": support.submit_full_runs, "check_submission": check_submission,
        "atomic_json": shared.atomic_json, "file_sha256": shared.file_sha256, "display": lambda *a: None}
    if ready_offline:
        book=json.loads((Path(__file__).resolve().parents[1]/"notebooks/01_tien_small_cnn.ipynb").read_text(encoding="utf-8"))
        ready=embedded_ready(book)
        config={}
        exec(tagged_source(ready,"configuration"),config)
        assert config["MODE"]=="submit" and not config["PACK_OUTPUT"]
        env={**config,**env}
        exec(tagged_source(ready,"runtime"),env)
        exec(tagged_source(ready,"official-split"),env)
        env["build_competition_model"]=literal_factory
        env["v7_loader"]=support.v7_loader
        def forbid_train(*a, **kw): raise AssertionError("Offline ready notebook must never train")
        env["train_common"]=forbid_train
        monkeypatch.setattr(torch.nn.Module,"__init__",forbid_train)
        monkeypatch.setattr(torch.optim.Optimizer,"__init__",forbid_train)
        workflow=tagged_source(ready,"workflow")
    exec(compile(workflow, "submit-workflow-fixture", "exec"), env)
    if ready_offline:
        exec("".join(ready["cells"][-1]["source"]),env)
        assert json.loads((out/"workflow_status.json").read_text())["training_run_here"] is False
    result = pd.read_csv(tmp_path / "submission.csv")
    assert result.eeg_id.tolist() == [7, 11, 9] and len(result) == 3
    assert called == [False]  # Submission never requests pretrained downloads.
    record = json.loads((out / "submission_manifest.json").read_text())
    assert not record["test_labels_used"] and not record["pretrained_downloaded"]
    assert record["submission_sha256"] == shared.file_sha256(tmp_path / "submission.csv")
    assert (out / "submission.csv").read_bytes() == (tmp_path / "submission.csv").read_bytes()


@pytest.mark.parametrize("public_test_available", [True, False])
def test_all_orchestrates_development_then_fresh_full_fit_without_training(v7, tmp_path, monkeypatch, public_test_available):
    """Exercise orchestration with plain Python sentinels, never a neural model."""
    def forbidden(*a, **kw): raise AssertionError("No real model, optimizer or weight loading in this software fixture")
    monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", forbidden)
    monkeypatch.setattr(torch, "load", forbidden)
    metadata, mapping = tiny_metadata()
    mapping_path=tmp_path/"mapping.csv"; mapping.to_csv(mapping_path,index=False)
    frame, manifest=shared.freeze_or_load_split(metadata,tmp_path/"split",create=True,existing_folds=mapping_path)
    data=tmp_path/"data"; data.mkdir(); (data/"train_spectrograms").mkdir()
    metadata.to_csv(data/"train.csv",index=False)
    if public_test_available:
        pd.DataFrame({"eeg_id":[99],"spectrogram_id":[1]}).to_csv(data/"test.csv",index=False)
        (data/"test_spectrograms").mkdir()
    class PreflightOnly:
        def __init__(self, rows, *a, **kw): self.rows=rows.reset_index(drop=True)
        def __len__(self): return len(self.rows)
        def __getitem__(self,i):
            row=self.rows.iloc[i]
            return {"label_id":int(row.label_id),"inputs":torch.zeros(8,100,300),
                "target_probs":torch.tensor(shared.normalized_votes(self.rows.iloc[[i]])[0],dtype=torch.float32),
                "vote_count":int(row[list(VOTE_COLUMNS)].sum())}
    initializations=[]; stages=[]; previews=[]
    def plain_initialization(name, protocol, *, pretrained):
        sentinel=object(); initializations.append(sentinel); return sentinel
    def software_stage(factory, rows, spec, run, recipe, *, stage="development", final_epochs=None, **kw):
        sentinel=factory()  # Plain object, not nn.Module; no forward/backward/optimizer.
        assert sentinel is initializations[-1]
        train, val=stage_rows(rows,stage)
        stages.append((stage,len(train),0 if val is None else len(val),final_epochs))
        cfg={"completed":True,"stage":stage,"model_name":"small_cnn","best_epoch":3,
            "protocol":copy.deepcopy(env["PROTOCOL"]),"split_sha256":recipe["fold_sha256"],
            "metadata_sha256":recipe["metadata_sha256"],"train_rows":len(train),"validation_rows":0 if val is None else len(val)}
        run.mkdir(parents=True,exist_ok=True)
        (run/"config.json").write_text(json.dumps(cfg))
        shared.write_artifact_manifest(run)
        return sentinel,cfg
    def reload_fixture(factory, rows, spec, run, **kw):
        return object(),json.loads((run/"config.json").read_text()),{"software_test_only":True}
    def preview_fixture(paths, rows, spec, output, **kw):
        previews.extend(paths)
        result=probability_frame(rows.eeg_id,np.full((len(rows),6),1/6))
        result.to_csv(output,index=False)
        shared.atomic_json(output.parent/"submission_manifest.json",{"software_test_only":True,"rows":len(rows)})
        return result
    def evaluation_fixture(rows, run):
        evaluation=run/"evaluation"; evaluation.mkdir()
        pd.DataFrame({"software_test_only":[True]}).to_csv(evaluation/"per_class.csv",index=False)
        pixel=base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=")
        for name in ("learning_curve.png","confusion_matrix.png"): (evaluation/name).write_bytes(pixel)
        return {"mean_kl":0.,"software_test_only":True}
    root=Path(__file__).resolve().parents[1]
    book=json.loads((root/"notebooks/01_tien_small_cnn.ipynb").read_text(encoding="utf-8"))
    ready=json.dumps(embedded_ready(book))
    workflow=tagged_source(book,"workflow")
    out=tmp_path/"output"
    env={**vars(shared),"MODE":"all","DATA_ROOT":data,"OUT_DIR":out,"SPLIT_DIR":out/"split",
        "SUBMISSION_PATH":out/"submission.csv","MODEL_NAME":"small_cnn","RESTORE_RUN_DIR":None,
        "RESTORE_DEVELOPMENT_RUN_DIR":None,"RESTORE_FULL_RUN_DIR":None,"REQUIRE_GPU":False,
        "USE_AMP":True,"SEED":42,"USE_MASKING":True,"REPRESENTATION":"full_plus_center","USE_PRETRAINED":False,
        "LOSS_MODE":"hybrid","OFFICIAL_MAPPING_ZLIB":"unused-fixture","OFFICIAL_MANIFEST":manifest,
        "OFFICIAL_SHA256":manifest["fold_sha256"],"RUNTIME_SOURCE":"# software fixture only",
        "NUM_WORKERS":0,"FULL_EPOCHS":None,"MAKE_PUBLIC_PREVIEW":True,"SUBMISSION_NOTEBOOK_JSON":ready,
        "restore_official_split":lambda *a:None,"restore_official_fold_vector":lambda *a:None,
        "freeze_or_load_split":lambda *a,**kw:(frame,manifest),
        "V7SpectrogramDataset":PreflightOnly,"build_competition_model":plain_initialization,
        "train_common":software_stage,"verify_validation_reload":reload_fixture,
        "export_run_evaluation":evaluation_fixture,"MEMBER":"software_fixture_only","PACK_OUTPUT":True,
        "EXPORT_TIMM_WHEEL":False,"notebook_logging":notebook_logging,
        "submit_full_runs":preview_fixture,"display":lambda *a:None}
    exec(compile(workflow,"all-orchestration-fixture","exec"),env)
    assert stages==[("development",162,18,None),("final",180,0,3)]
    assert len(initializations)==2 and initializations[0] is not initializations[1]
    assert env["development_run"]!=env["run"]
    assert env["preview_created"]==public_test_available
    assert len(previews)==int(public_test_available)
    summary=json.loads((out/"full_fit_summary.json").read_text())
    assert summary["trained_rows"]==180 and summary["independent_full_fit_validation_score"] is None
    progress=json.loads((out/"pipeline_progress.json").read_text())
    assert progress["stage"]=="full_train" and progress["status"]=="completed"
    ready_book=json.loads((out/"submit_ready.ipynb").read_text())
    code="".join(next(c for c in ready_book["cells"] if "configuration" in c["metadata"].get("tags",[]))["source"])
    assert "MODE = 'submit'" in code and "PACK_OUTPUT = False" in code
    for c in ready_book["cells"]:
        if c["cell_type"]=="code": compile("".join(c["source"]),"ready-submit","exec")
    import IPython.display
    monkeypatch.setattr(IPython.display,"display",lambda *a:None)
    final="".join(book["cells"][-1]["source"])
    exec(compile(final,"all-final-evaluation-fixture","exec"),env)
    status=json.loads((out/"workflow_status.json").read_text())
    assert status["mode"]=="all" and status["public_preview_only"]==public_test_available
    with zipfile.ZipFile(out/"small_cnn_v7_all_outputs.zip") as z:
        assert z.testzip() is None
        assert "submit_ready.ipynb" in z.namelist()
        assert "small_cnn_seed42_v7_development/evaluation/per_class.csv" in z.namelist()
        assert "small_cnn_seed42_v7_full_all_labeled/evaluation/per_class.csv" not in z.namelist()
    assert not list(out.rglob("*.pt"))  # This fixture never writes neural-network weights.
