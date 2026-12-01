"""Execute the label-free notebook on the public HMS example with QA-only random weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import nbformat
from nbclient import NotebookClient
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from hms_eeg.shared_protocol import PROTOCOL
from hms_eeg.small_cnn import SmallCNN


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    run=out/"qa_random_weights";run.mkdir(exist_ok=True)
    torch.manual_seed(42)
    model=SmallCNN()
    torch.save(model.state_dict(),run/"best.pt")
    config={"model_name":"small_cnn","stage":"development","completed":True,"seed":42,"best_epoch":0,
            "protocol":PROTOCOL,"software_test_only":True,
            "model_signature":hashlib.sha256(str(model).encode()).hexdigest()}
    (run/"config.json").write_text(json.dumps(config),encoding="utf-8")
    subprocess.run([sys.executable,str(ROOT/"scripts/build_kaggle_inference_notebook.py")],check=True)
    book=nbformat.read(ROOT/"notebooks/02_tien_kaggle_inference.ipynb",as_version=4)
    nbformat.validate(book)
    cell=next(c for c in book.cells if "configuration" in c.metadata.get("tags",[]))
    cell.source+=f"\nDATA_ROOT=Path({str(args.data_root.resolve())!r})\nMODEL_RUN_DIR=Path({str(run)!r})\nOUT_DIR=Path({str(out/'outputs')!r})\nNUM_WORKERS=0\nDEVICE='cpu'\ntorch.set_num_threads(2)\n"
    kernels=out/"jupyter/kernels/kaggle-qa";kernels.mkdir(parents=True,exist_ok=True)
    (kernels/"kernel.json").write_text(json.dumps({"argv":[sys.executable,"-m","ipykernel_launcher","-f","{connection_file}"],
          "display_name":"Kaggle QA","language":"python"}),encoding="utf-8")
    os.environ["JUPYTER_PATH"]=str(out/"jupyter")+os.pathsep+os.environ.get("JUPYTER_PATH","")
    NotebookClient(book,timeout=180,kernel_name="kaggle-qa",resources={"metadata":{"path":str(out)}}).execute()
    nbformat.write(book,out/"02_tien_kaggle_inference.executed.ipynb")
    result=pd.read_csv(out/"outputs/submission.csv")
    assert result.eeg_id.tolist()==pd.read_csv(args.data_root/"test.csv").eeg_id.tolist()
    assert ((result.iloc[:,1:].sum(axis=1)-1).abs()<1e-5).all()
    status=json.loads((out/"outputs/submission_info.json").read_text())
    assert status["software_test_only"] and not status["test_labels_available"]
    assert status["status"]=="submission_created_not_scored"
    print(json.dumps({"status":"PASS","cells":len(book.cells),"rows":len(result),
                      "weights":"random QA only","submitted_to_kaggle":False},indent=2))


if __name__=="__main__":
    main()
