"""Execute the standalone notebook in an isolated working directory on synthetic data.

Run with a Python environment containing torch, pyarrow, nbclient and ipykernel.
The real deliverable keeps DEMO_MODE=False and contains no synthetic results.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path("runs/shared_notebook_qa"))
    parser.add_argument("--data-root",type=Path,help="Execute preparation with real HMS and the embedded official split")
    parser.add_argument("--legacy-v6",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if not args.legacy_v6:
        if args.data_root is None: parser.error("V7 needs --data-root; historical synthetic fixture requires --legacy-v6")
        subprocess.run([sys.executable,str(root/"scripts/check_competition_notebooks.py"),"--data-root",str(args.data_root),
                        "--output",str(args.output),"--only","00_shared_hms_pipeline.ipynb"],check=True)
        return
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,str(root/"scripts/build_shared_notebook.py"),"--legacy-v6"],check=True)
    notebook=nbformat.read(root/"notebooks/00_shared_hms_pipeline.ipynb",as_version=4)
    nbformat.validate(notebook)
    assert "final-evaluation" in notebook.cells[-1].metadata.get("tags",[])
    config=next(c for c in notebook.cells if "configuration" in c.metadata.get("tags",[]))
    helper=next(c for c in notebook.cells if c.cell_type=="code" and "def train_common(" in c.source)
    helper.source += '''
torch.set_num_threads(2)
def forbidden_model_execution(*args, **kwargs):
    raise AssertionError("Shared preparation must not construct a model or optimizer")
torch.nn.Module.__init__ = forbidden_model_execution
torch.optim.Optimizer.__init__ = forbidden_model_execution
'''
    if args.data_root:
        config.source += "\nDATA_ROOT = Path(" + repr(str(args.data_root.resolve())) + ")\n"
        config.source += "SPLIT_DIR = Path(" + repr(str(out/"official_split")) + ")\n"
    else:
        config.source=config.source.replace("DEMO_MODE = False","DEMO_MODE = True")
    kernel_root=out/"jupyter"
    kernel_dir=kernel_root/"kernels"/"hms-shared-qa"
    kernel_dir.mkdir(parents=True,exist_ok=True)
    (kernel_dir/"kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
                                                   "display_name":"HMS shared QA","language":"python"}),encoding="utf-8")
    old=os.environ.get("JUPYTER_PATH","")
    os.environ["JUPYTER_PATH"]=str(kernel_root)+(os.pathsep+old if old else "")
    client=NotebookClient(notebook,timeout=180,kernel_name="hms-shared-qa",resources={"metadata":{"path":str(out)}})
    client.execute()
    nbformat.write(notebook,out/"00_shared_hms_pipeline.executed.ipynb")
    errors=[o for c in notebook.cells if c.cell_type=="code" for o in c.outputs if o.output_type=="error"]
    assert not errors
    outputs=out/"runs/hms_shared_outputs_v6_hybrid"
    for filename in ("split_audit.csv","signal_quality_status.json","metrics_prior_val.json",
                     "split_distributions.png","train_spectrogram_example.png","evaluation_status.json",
                     "data_preflight.json","preflight_window_checks.csv"):
        assert (outputs/filename).is_file(),filename
    assert not list(outputs.rglob("predictions_test.csv"))
    assert json.loads((outputs/"evaluation_status.json").read_text())["status"]=="not_run"
    preflight=json.loads((outputs/"data_preflight.json").read_text())
    assert preflight["status"]=="PASS" and not preflight["model_executed"]
    if args.data_root:
        assert preflight["fresh_windows_checked"]==64 and preflight["published_raw_hashes_verified"]
        objective=json.loads((outputs/"loss_preflight.json").read_text())
        assert objective["config"]["name"]=="kl_gated_hard_ce_focal_v1"
        terms=objective["components"]
        assert abs(terms["loss"]-(terms["kl"]+.1*terms["hard_ce_gated"]+.05*terms["focal_gated"]))<1e-6
    print(json.dumps({"status":"PASS","cells":len(notebook.cells),"executed_code_cells":sum(c.cell_type=="code" for c in notebook.cells),
                      "data":"real HMS" if args.data_root else "synthetic only","model_training":False,"test_evaluation":False},indent=2))


if __name__=="__main__":
    main()
