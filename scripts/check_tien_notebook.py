"""Execute Tien's notebook on real inputs or a clearly isolated synthetic training fixture."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("real-smoke", "synthetic-train"), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "real-smoke" and args.data_root is None:
        parser.error("--data-root is required for real-smoke")
    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    outputs = out/"outputs"
    subprocess.run([sys.executable, str(root/"scripts/build_tien_notebook.py")], check=True)
    book = nbformat.read(root/"notebooks/01_tien_small_cnn.ipynb", as_version=4)
    nbformat.validate(book)
    assert "final-evaluation" in book.cells[-1].metadata.get("tags", [])
    config = next(c for c in book.cells if "configuration" in c.metadata.get("tags", []))
    config.source += f"\nOUT_DIR = Path({str(outputs)!r})\nSPLIT_DIR = Path({str(out/'official_split')!r})\n"
    config.source += "REQUIRE_GPU = False\nNUM_WORKERS = 0\n"
    helper = next(c for c in book.cells if c.cell_type == "code" and "def train_common(" in c.source)
    helper.source += "\ntorch.set_num_threads(2)\n"
    if args.mode == "real-smoke":
        config.source += f"RUN_TRAIN = False\nDATA_ROOT = Path({str(args.data_root.resolve())!r})\n"
    else:
        config.source += "DEMO_MODE = True\nRUN_FULL_SIGNAL_AUDIT = True\n"
        helper.source += 'PROTOCOL["epochs"] = 1  # QA fixture only, never released\n'
        train = next(c for c in book.cells if "tien-model-training" in c.metadata.get("tags", []))
        assert 'if DEMO_MODE:\n        raise RuntimeError' in train.source
        train.source = train.source.replace('if DEMO_MODE:\n        raise RuntimeError',
                                           'if False:  # Synthetic QA copy only\n        raise RuntimeError')
    kernel_root = out/"jupyter"
    kernel_dir = kernel_root/"kernels"/"tien-qa"
    kernel_dir.mkdir(parents=True, exist_ok=True)
    (kernel_dir/"kernel.json").write_text(json.dumps({
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Tien QA", "language": "python"}), encoding="utf-8")
    old = os.environ.get("JUPYTER_PATH", "")
    os.environ["JUPYTER_PATH"] = str(kernel_root)+(os.pathsep+old if old else "")
    NotebookClient(book, timeout=300, kernel_name="tien-qa",
                   resources={"metadata": {"path": str(out)}}).execute()
    nbformat.write(book, out/"01_tien_small_cnn.executed.ipynb")
    assert not [o for c in book.cells if c.cell_type == "code" for o in c.outputs if o.output_type == "error"]
    spec = json.loads((outputs/"model_spec.json").read_text(encoding="utf-8"))
    assert spec["parameters"] == 24230
    status = json.loads((outputs/"evaluation_status.json").read_text())
    assert not list(outputs.rglob("predictions_test.csv"))
    if args.mode == "real-smoke":
        assert status["status"] == "not_run" and not status["synthetic"]
        assert not list(outputs.rglob("best.pt"))
    else:
        assert status["status"] == "completed" and status["synthetic"]
        run = outputs/"small_cnn_seed42_v1_development"
        cfg = json.loads((run/"config.json").read_text())
        assert cfg["protocol"]["epochs"] == 1 and cfg["completed"]
        for name in ("best.pt", "last.pt", "history.csv", "predictions_val.csv", "evaluation/summary.csv",
                     "evaluation/per_class.csv", "evaluation/confusion_matrix.png", "evaluation/learning_curve.png"):
            assert (run/name).is_file(), name
        assert (outputs/"TIEN_RUN_REPORT.md").is_file()
        with zipfile.ZipFile(outputs/"tien_small_cnn_outputs.zip") as archive:
            names = archive.namelist()
        assert {"results_summary.csv", "small_cnn.py", "model_spec.json", "TIEN_RUN_REPORT.md"}.issubset(names)
        assert not any("synthetic_data" in name or "synthetic_split" in name or "test.csv" in name for name in names)
        # Mark the isolated artifacts so they cannot be mistaken for an HMS experiment.
        (out/"SYNTHETIC_QA_ONLY.txt").write_text("Synthetic fixture: software validation only; not HMS results.")
    print(json.dumps({"status": "PASS", "mode": args.mode, "cells": len(book.cells),
                      "parameters": spec["parameters"], "test_evaluation": False}, indent=2))


if __name__ == "__main__":
    main()
