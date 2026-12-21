"""Execute released notebooks in data-only check mode with neural init forbidden."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import os
os.environ.setdefault("MPLBACKEND","Agg")

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"));sys.path.insert(0,str(ROOT/"scripts"))
from build_phase2_notebooks import BOOKS
import torch


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--data-root",required=True)
    parser.add_argument("--output",default="runs/phase2_data_checks")
    parser.add_argument("--samples",type=int,default=12)
    args=parser.parse_args();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    previous=torch.nn.Module.__init__;previous_adam=torch.optim.AdamW.__init__
    def forbid(*a,**k):raise AssertionError("Data-only check must not construct a neural model or optimizer")
    torch.nn.Module.__init__=forbid;torch.optim.AdamW.__init__=forbid
    records=[]
    try:
        for filename,experiment,member,mode in BOOKS:
            book=json.loads((ROOT/"notebooks"/filename).read_text(encoding="utf-8"))
            work=out/Path(filename).stem
            namespace={"__name__":"__main__","display":lambda value:None}
            start=time.perf_counter()
            for index,cell in enumerate(book["cells"]):
                if cell["cell_type"]!="code":continue
                source="".join(cell["source"])
                exec(compile(source,filename+f":cell{index}","exec"),namespace)
                if "configuration" in cell["metadata"].get("tags",[]):
                    namespace.update(MODE="check",DATA_ROOT=Path(args.data_root),OUT_DIR=work,
                        SPLIT_DIR=work/"official_v7_split",PREFLIGHT_SAMPLES=args.samples,
                        AUTO_INSTALL_TIMM=False,CWT_CACHE_DIR=None,NUM_WORKERS=0,PACK_OUTPUT=False)
            record={"notebook":filename,"status":"PASS","mode":"check","experiment":experiment,
                "seconds":time.perf_counter()-start,"metadata_rows":len(namespace["frame"]),
                "split_sha256":namespace["OFFICIAL_SHA256"],"runtime_sha256":namespace["RUNTIME_SHA256"],
                "loss":namespace["PROTOCOL"]["loss"],"model_construction_forbidden":True,"neural_training_run":False}
            records.append(record);print("CHECK PASSED:",filename,round(record["seconds"],2),"seconds",flush=True)
    finally:
        torch.nn.Module.__init__=previous;torch.optim.AdamW.__init__=previous_adam
    (out/"validation.json").write_text(json.dumps(records,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":main()
