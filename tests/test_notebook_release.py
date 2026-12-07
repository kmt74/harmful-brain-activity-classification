"""Kaggle upload budget, shared recipe and diagnostics; no neural model runs."""
import ast
import base64
import json
from pathlib import Path
import runpy
import sys
import zlib

import pytest
import torch

from hms_eeg.notebook_support import notebook_logging
from hms_eeg.notebook_support import _notebook_json
from hms_eeg import shared_protocol as shared

ROOT=Path(__file__).resolve().parents[1]


def test_every_deliverable_and_generated_submit_fit_upload_budget_and_share_pipeline():
    builder=runpy.run_path(str(ROOT/"scripts/build_competition_notebooks.py"))
    runtime=None; config=None; split=None
    files=["00_shared_hms_pipeline.ipynb",*[m[0] for m in builder["MEMBERS"]]]
    for name in files:
        book=json.loads((ROOT/"notebooks"/name).read_text(encoding="utf-8"))
        size=builder["verify_source_budget"](book,name)
        assert max(size.values())<900000
        by_tag={tag:c for c in book["cells"] for tag in c["metadata"].get("tags",[])}
        assert len(book["cells"])>=50
        actual="\n\n".join("".join(c["source"]) for c in book["cells"] if "runtime" in c["metadata"].get("tags",[]))
        assert "def hybrid_loss_components" in actual and "def _train_common_impl" in actual
        assert "exec(compile(RUNTIME_SOURCE" not in actual
        runtime=actual if runtime is None else runtime
        assert actual==runtime
        config_ast=ast.parse("".join(by_tag["configuration"]["source"]))
        init=next(n for n in config_ast.body if isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id=="USE_PRETRAINED" for t in n.targets))
        assert ast.literal_eval(init.value) is False
        config_ast.body=[n for n in config_ast.body if not (isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id in {"MODE","MODEL_NAME","MEMBER"} for t in n.targets))]
        actual_config=ast.dump(config_ast,include_attributes=False)
        config=actual_config if config is None else config
        assert actual_config==config
        assets={n.targets[0].id:n.value for n in ast.walk(ast.parse("".join(by_tag["official-split"]["source"])))
            if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
        packed=ast.literal_eval(assets["OFFICIAL_MAPPING_ZLIB"])
        split=packed if split is None else split
        assert packed==split
        ready=json.loads(zlib.decompress(base64.b64decode(ast.literal_eval(assets["SUBMISSION_NOTEBOOK_ZLIB"]))))
        assert max(builder["verify_source_budget"](ready,name+"-ready").values())<900000
        assert len(json.dumps(ready).encode())<900000
        for c in book["cells"]+ready["cells"]:
            if c["cell_type"]=="code":
                assert not c["outputs"] and c["execution_count"] is None
                compile("".join(c["source"]),name,"exec")
    oversize={"cells":[{"cell_type":"code","source":["#"*1000000]}]}
    with pytest.raises(ValueError,match="release budget"):
        builder["verify_source_budget"](oversize,"must-reject")
    assert (ROOT/"notebooks/03_tien_efficientnet_b2.ipynb").read_bytes()==(ROOT/"notebooks/06_tien_efficientnet_b2.ipynb").read_bytes()


@pytest.mark.parametrize("fails",[False,True])
def test_notebook_logger_preserves_console_exception_and_environment(tmp_path,fails):
    def action():
        with notebook_logging(tmp_path,"before_torch_import",settings={"model":"software_fixture"}):
            print("stdout marker")
            print("stderr marker",file=sys.stderr)
            if fails:raise ValueError("deliberate diagnostic fixture")
    if fails:
        with pytest.raises(ValueError,match="diagnostic fixture"):action()
    else:action()
    state=json.loads((tmp_path/"notebook_status.json").read_text())
    assert state["status"]==("failed" if fails else "completed")
    log=(tmp_path/"notebook.log").read_text()
    assert "stdout marker" in log and "stderr marker" in log
    if fails:assert "Traceback" in log and state["error_type"]=="ValueError"
    assert "torch" in json.loads((tmp_path/"environment.json").read_text())["packages"]
    assert len((tmp_path/"notebook_events.jsonl").read_text().splitlines())==2


def test_atomic_checkpoint_keeps_previous_file_when_serialization_fails(tmp_path,monkeypatch):
    target=tmp_path/"software_fixture.pt"
    shared.atomic_torch_save({"software_test_only":True,"x":torch.arange(3)},target)
    original=target.read_bytes()
    assert torch.equal(torch.load(target,weights_only=True)["x"],torch.arange(3))
    def failure(value,path):
        Path(path).write_bytes(b"incomplete software fixture")
        raise OSError("simulated disk write failure")
    monkeypatch.setattr(torch,"save",failure)
    with pytest.raises(OSError,match="disk write"):
        shared.atomic_torch_save({},target)
    assert target.read_bytes()==original


def test_atomic_log_retries_transient_windows_sharing_violation(tmp_path,monkeypatch):
    original=Path.replace
    calls=[]
    def once_locked(source,target):
        calls.append(target)
        if len(calls)==1:raise PermissionError("temporary sharing violation")
        return original(source,target)
    monkeypatch.setattr(Path,"replace",once_locked)
    _notebook_json(tmp_path/"status.json",{"status":"completed"})
    assert len(calls)==2 and json.loads((tmp_path/"status.json").read_text())["status"]=="completed"
