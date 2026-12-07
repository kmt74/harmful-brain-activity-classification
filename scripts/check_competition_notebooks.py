"""Execute v7 check mode only. Forbid model and optimizer construction explicitly."""
import argparse
import ast
import base64
import contextlib
import hashlib
import json
import io
import os
from pathlib import Path
import sys
import zlib

import nbformat
from nbclient import NotebookClient
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from build_competition_notebooks import verify_source_budget
FILES = ["00_shared_hms_pipeline.ipynb", "01_tien_small_cnn.ipynb", "02_nhuong_resnet18.ipynb",
         "03_thao_efficientnet_b0.ipynb", "04_manh_efficientnetv2_b3.ipynb", "05_kien_convnext_tiny.ipynb",
         "06_tien_efficientnet_b2.ipynb"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=FILES)
    parser.add_argument("--executor",choices=("inline","jupyter"),default="inline",
                        help="Inline executes the exact cells without a local kernel/socket; jupyter uses nbclient")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    kernel_root = args.output.resolve() / "jupyter"
    kernel = kernel_root / "kernels/v7-check"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "V7 data only", "language": "python"}))
    os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    results = []
    common_runtime, common_config, common_contract = None, None, None
    for name in ([args.only] if args.only else FILES):
        path = ROOT / "notebooks" / name
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        size=verify_source_budget(book,path.name)
        assert "final-evaluation" in book.cells[-1].metadata.get("tags", [])
        out = (args.output / path.stem).resolve()
        out.mkdir(parents=True, exist_ok=True)
        config = next(c for c in book.cells if "configuration" in c.metadata.get("tags", []))
        tree=ast.parse(config.source)
        tree.body=[n for n in tree.body if not (isinstance(n,ast.Assign) and any(
            isinstance(t,ast.Name) and t.id in {"MODE","MEMBER","MODEL_NAME"} for t in n.targets))]
        signature=ast.dump(tree,include_attributes=False)
        common_config=signature if common_config is None else common_config
        assert signature==common_config,"Member config differs beyond backbone/member/default mode"
        asset=next(c for c in book.cells if "official-split" in c.metadata.get("tags",[]))
        packed=ast.literal_eval(next(n.value for n in ast.walk(ast.parse(asset.source)) if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=="SUBMISSION_NOTEBOOK_ZLIB" for t in n.targets)))
        ready=json.loads(zlib.decompress(base64.b64decode(packed)))
        nbformat.validate(nbformat.from_dict(ready))
        ready_size=verify_source_budget(ready,path.name+"-ready")
        config.source += (f"\nMODE='check'\nDATA_ROOT=Path({str(args.data_root.resolve())!r})"
                          f"\nOUT_DIR=Path({str(out/'outputs')!r})\nSPLIT_DIR=OUT_DIR/'development_split'\nNUM_WORKERS=0\n")
        runtimes=[c for c in book.cells if "runtime" in c.metadata.get("tags", [])]
        runtime=runtimes[0]
        runtime_source="\n\n".join(c.source for c in runtimes)
        common_runtime=runtime_source if common_runtime is None else common_runtime
        assert runtime_source==common_runtime,"Common runtime differs across notebooks"
        runtime.source += '''
torch.set_num_threads(2)
def forbidden_model_or_optimizer(*args, **kwargs):
    raise AssertionError("Data-only check must not construct a backbone or optimizer")
torch.nn.Module.__init__ = forbidden_model_or_optimizer
torch.optim.Optimizer.__init__ = forbidden_model_or_optimizer
'''
        if args.executor=="jupyter":
            NotebookClient(book, timeout=180, kernel_name="v7-check", resources={"metadata": {"path": str(out)}}).execute()
        else:
            namespace={"__name__":"__main__","display":lambda *a,**kw:None}
            old_module_init,old_optimizer_init=torch.nn.Module.__init__,torch.optim.Optimizer.__init__
            try:
                for index,c in enumerate(book.cells):
                    if c.cell_type!="code":continue
                    stream=io.StringIO()
                    with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                        exec(compile(c.source,f"{name}:cell-{index}","exec"),namespace)
                    c.execution_count=index+1
                    c.outputs=[nbformat.v4.new_output("stream",name="stdout",text=stream.getvalue())]
            finally:
                torch.nn.Module.__init__,torch.optim.Optimizer.__init__=old_module_init,old_optimizer_init
        nbformat.write(book, out / "executed.ipynb")
        assert not [o for c in book.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
        status = json.loads((out / "outputs/workflow_status.json").read_text())
        preflight = json.loads((out / "outputs/data_preflight.json").read_text())
        assert status["mode"] == "check" and not status["training_run_here"] and not status["submission_created"]
        assert preflight["status"] == "PASS" and preflight["full_fit_rows"] == 106800
        assert not list((out / "outputs").rglob("*.pt"))
        contract=json.loads((out/"outputs/pipeline_contract.json").read_text())
        assert contract["strict_backbone_comparison"]
        hashes={k:contract[k] for k in ("protocol_sha256","runtime_sha256","split_sha256")}
        common_contract=hashes if common_contract is None else common_contract
        assert hashes==common_contract,"Effective pipeline recipe/runtime/split differs"
        assert json.loads((out/"outputs/notebook_status.json").read_text())["status"]=="completed"
        assert (out/"outputs/notebook.log").is_file() and (out/"outputs/environment.json").is_file()
        item = {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "PASS",
                "cells": len(book.cells), "preflight": preflight, "model_executed": False, "training": False,
                "size":size,"ready_size":ready_size,"common_pipeline":hashes,"strict_backbone_comparison":True,
                "executor":args.executor,"actual_file_bytes":path.stat().st_size}
        results.append(item)
        (args.output / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
