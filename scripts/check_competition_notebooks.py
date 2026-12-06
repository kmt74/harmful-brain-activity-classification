"""Execute v7 check mode only. Forbid model and optimizer construction explicitly."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
FILES = ["00_shared_hms_pipeline.ipynb", "01_tien_small_cnn.ipynb", "02_nhuong_resnet18.ipynb",
         "03_thao_efficientnet_b0.ipynb", "04_manh_efficientnetv2_b3.ipynb", "05_kien_convnext_tiny.ipynb",
         "06_tien_efficientnet_b2.ipynb"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=FILES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    kernel_root = args.output.resolve() / "jupyter"
    kernel = kernel_root / "kernels/v7-check"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "V7 data only", "language": "python"}))
    os.environ["JUPYTER_PATH"] = str(kernel_root) + os.pathsep + os.environ.get("JUPYTER_PATH", "")
    results = []
    for name in ([args.only] if args.only else FILES):
        path = ROOT / "notebooks" / name
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        assert "final-evaluation" in book.cells[-1].metadata.get("tags", [])
        out = (args.output / path.stem).resolve()
        out.mkdir(parents=True, exist_ok=True)
        config = next(c for c in book.cells if "configuration" in c.metadata.get("tags", []))
        config.source += (f"\nMODE='check'\nDATA_ROOT=Path({str(args.data_root.resolve())!r})"
                          f"\nOUT_DIR=Path({str(out/'outputs')!r})\nSPLIT_DIR=OUT_DIR/'development_split'\nNUM_WORKERS=0\n")
        runtime = next(c for c in book.cells if "runtime" in c.metadata.get("tags", []))
        runtime.source += '''
torch.set_num_threads(2)
def forbidden_model_or_optimizer(*args, **kwargs):
    raise AssertionError("Data-only check must not construct a backbone or optimizer")
torch.nn.Module.__init__ = forbidden_model_or_optimizer
torch.optim.Optimizer.__init__ = forbidden_model_or_optimizer
'''
        NotebookClient(book, timeout=180, kernel_name="v7-check", resources={"metadata": {"path": str(out)}}).execute()
        nbformat.write(book, out / "executed.ipynb")
        assert not [o for c in book.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
        status = json.loads((out / "outputs/workflow_status.json").read_text())
        preflight = json.loads((out / "outputs/data_preflight.json").read_text())
        assert status["mode"] == "check" and not status["training_run_here"] and not status["submission_created"]
        assert preflight["status"] == "PASS" and preflight["full_fit_rows"] == 106800
        assert not list((out / "outputs").rglob("*.pt"))
        item = {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "status": "PASS",
                "cells": len(book.cells), "preflight": preflight, "model_executed": False, "training": False}
        results.append(item)
        (args.output / "validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(item), flush=True)


if __name__ == "__main__":
    main()
