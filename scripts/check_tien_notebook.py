"""Check real notebook data without running a model, or use an explicit synthetic train fixture."""
import argparse
import hashlib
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
    parser.add_argument("--mode", choices=("real-check", "real-smoke", "synthetic-train", "synthetic-reload", "synthetic-resume"), required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--restore", type=Path, help="Prior synthetic run directory for synthetic-reload")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-v6", action="store_true")
    args = parser.parse_args()
    real_check = args.mode in {"real-check", "real-smoke"}
    if real_check and args.data_root is None:
        parser.error("--data-root is required for real-check")
    if args.mode in {"synthetic-reload", "synthetic-resume"} and args.restore is None:
        parser.error("--restore is required for synthetic-reload or synthetic-resume")
    root = Path(__file__).resolve().parents[1]
    if not args.legacy_v6:
        if not real_check: parser.error("Synthetic v6 fixture requires --legacy-v6; v7 release checks do not train a model")
        subprocess.run([sys.executable,str(root/"scripts/check_competition_notebooks.py"),"--data-root",str(args.data_root),
                        "--output",str(args.output),"--only","01_tien_small_cnn.ipynb"],check=True)
        return
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    outputs = out/"outputs"
    subprocess.run([sys.executable, str(root/"scripts/build_tien_notebook.py"), "--legacy-v6"], check=True)
    book = nbformat.read(root/"notebooks/01_tien_small_cnn.ipynb", as_version=4)
    nbformat.validate(book)
    assert "final-evaluation" in book.cells[-1].metadata.get("tags", [])
    config = next(c for c in book.cells if "configuration" in c.metadata.get("tags", []))
    config.source += f"\nOUT_DIR = Path({str(outputs)!r})\nSPLIT_DIR = Path({str(out/'official_split')!r})\n"
    config.source += "REQUIRE_GPU = False\nNUM_WORKERS = 0\n"
    helper = next(c for c in book.cells if c.cell_type == "code" and "def train_common(" in c.source)
    helper.source += "\ntorch.set_num_threads(2)\n"
    if real_check:
        config.source += f"RUN_TRAIN = False\nDATA_ROOT = Path({str(args.data_root.resolve())!r})\n"
        helper.source += '''
def forbidden_model_execution(*args, **kwargs):
    raise AssertionError("Real-check must not construct a model or optimizer")
torch.nn.Module.__init__ = forbidden_model_execution
torch.optim.Optimizer.__init__ = forbidden_model_execution
'''
    else:
        config.source += "DEMO_MODE = True\nRUN_FULL_SIGNAL_AUDIT = True\n"
        helper.source += 'PROTOCOL["epochs"] = 1\nLEGACY_PROTOCOL_V5["epochs"] = 1  # QA fixture only, never released\n'
        train = next(c for c in book.cells if "tien-model-training" in c.metadata.get("tags", []))
        assert 'if DEMO_MODE:\n        raise RuntimeError' in train.source
        train.source = train.source.replace('if DEMO_MODE:\n        raise RuntimeError',
                                           'if False:  # Synthetic QA copy only\n        raise RuntimeError')
        if args.mode == "synthetic-reload":
            config.source += f"RUN_TRAIN = False\nRELOAD_RUN_DIR = Path({str(args.restore.resolve())!r})\n"
        elif args.mode == "synthetic-resume":
            config.source += f"RESTORE_RUN_DIR = Path({str(args.restore.resolve())!r})\n"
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
    assert spec["expected_parameters"] == 24230
    if real_check:
        assert spec["parameters"] is None and not spec["model_constructed"]
    else:
        assert spec["parameters"] == 24230 and spec["model_constructed"]
    status = json.loads((outputs/"evaluation_status.json").read_text())
    assert not list(outputs.rglob("predictions_test.csv"))
    preflight = json.loads((outputs/"data_preflight.json").read_text())
    assert preflight["status"] == "PASS" and not preflight["model_executed"]
    if real_check:
        assert preflight["fresh_windows_checked"] == 64 and preflight["published_raw_hashes_verified"]
        objective = json.loads((outputs/"loss_preflight.json").read_text())
        assert objective["config"]["name"] == "kl_gated_hard_ce_focal_v1"
        terms = objective["components"]
        assert abs(terms["loss"]-(terms["kl"]+.1*terms["hard_ce_gated"]+.05*terms["focal_gated"])) < 1e-6
        assert status["status"] == "not_run" and not status["synthetic"]
        assert not list(outputs.rglob("best.pt"))
    else:
        assert status["status"] == "completed" and status["synthetic"]
        run = outputs/"small_cnn_seed42_v6_hybrid_development"
        cfg = json.loads((run/"config.json").read_text())
        assert cfg["protocol"]["epochs"] == 1 and cfg["completed"]
        for name in ("best.pt", "last.pt", "history.csv", "predictions_val.csv", "evaluation/summary.csv",
                     "evaluation/per_class.csv", "evaluation/confusion_matrix.png", "evaluation/learning_curve.png",
                     "run.log", "events.jsonl", "run_status.json", "reload_verification.json", "artifact_manifest.json"):
            assert (run/name).is_file(), name
        verification = json.loads((run/"reload_verification.json").read_text())
        assert verification["status"] == "PASS" and not verification["test_accessed"]
        events = [json.loads(line) for line in (run/"events.jsonl").read_text(encoding="utf-8").splitlines()]
        batches = [row for row in events if row["event"] == "batch"]
        assert len(batches) == 9 and [r["step"] for r in batches] == list(range(1,10))
        assert all(r["batch_kl"] >= 0 and r["gradient_norm"] >= 0 for r in batches)
        if args.mode in {"synthetic-reload", "synthetic-resume"}:
            assert (run/"last.pt").read_bytes() == (args.restore/"last.pt").read_bytes()
            assert (run/"history.csv").read_bytes() == (args.restore/"history.csv").read_bytes()
        assert (outputs/"TIEN_RUN_REPORT.md").is_file()
        with zipfile.ZipFile(outputs/"tien_small_cnn_outputs.zip") as archive:
            names = archive.namelist()
            bundle = json.loads(archive.read("bundle_manifest.json"))
            assert bundle["synthetic"] and set(bundle["files"]) == set(names)-{"bundle_manifest.json"}
            for name, info in bundle["files"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == info["sha256"], name
            archive.extractall(out/"unpacked")  # This archive was generated locally by this test.
        assert {"results_summary.csv", "small_cnn.py", "model_spec.json", "TIEN_RUN_REPORT.md", "reload_weights.py",
                "RELOAD_INSTRUCTIONS.md", "reproducibility/train_folds.csv", "reproducibility/split_manifest.json"}.issubset(names)
        assert not any("synthetic_data" in name or "synthetic_split" in name or "test.csv" in name for name in names)
        archive_sha = hashlib.sha256((outputs/"tien_small_cnn_outputs.zip").read_bytes()).hexdigest()
        assert (outputs/"tien_small_cnn_outputs.zip.sha256").read_text().split()[0] == archive_sha
        import torch
        import pandas as pd
        torch.save(torch.zeros(2,4,100,300), out/"preprocessed_tensor.pt")
        subprocess.run([sys.executable, str(out/"unpacked/reload_weights.py"), "--run-dir",
                        str(out/"unpacked/small_cnn_seed42_v6_hybrid_development"), "--tensor", str(out/"preprocessed_tensor.pt"),
                        "--output", str(out/"reloaded_probabilities.csv")], check=True)
        probabilities = pd.read_csv(out/"reloaded_probabilities.csv").iloc[:,1:]
        assert probabilities.shape == (2,6) and ((probabilities.sum(axis=1)-1).abs()<1e-6).all()
        # Mark the isolated artifacts so they cannot be mistaken for an HMS experiment.
        (out/"SYNTHETIC_QA_ONLY.txt").write_text("Synthetic fixture: software validation only; not HMS results.")
    print(json.dumps({"status": "PASS", "mode": args.mode, "cells": len(book.cells),
                      "parameters": spec["parameters"], "model_training": not real_check,
                      "test_evaluation": False}, indent=2))


if __name__ == "__main__":
    main()
