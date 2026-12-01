"""Load exported Small CNN weights; optionally predict already preprocessed (B,4,100,300) tensors.

Copy this script as reload_weights.py beside the exported small_cnn.py.
For raw HMS Parquet, use the notebook's RELOAD_RUN_DIR mode so preprocessing stays identical.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

try:
    from small_cnn import SmallCNN
except ModuleNotFoundError:
    from hms_eeg.small_cnn import SmallCNN


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_small_cnn(run_dir, *, checkpoint="best.pt", device="cpu"):
    run_dir = Path(run_dir)
    if checkpoint not in {"best.pt", "final.pt"}:
        raise ValueError("Choose best.pt or final.pt")
    manifest = run_dir/"artifact_manifest.json"
    if manifest.is_file():
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        for name in (checkpoint, "config.json"):
            if name not in files or sha256(run_dir/name) != files[name]["sha256"]:
                raise ValueError(f"Artifact checksum mismatch: {name}")
    config = json.loads((run_dir/"config.json").read_text(encoding="utf-8"))
    model = SmallCNN().to(device)
    if config["model_name"] != "small_cnn" or config["model_signature"] != hashlib.sha256(str(model).encode()).hexdigest():
        raise ValueError("Weights are not from the exported Small CNN architecture")
    if (checkpoint == "best.pt") != (config["stage"] == "development"):
        raise ValueError("Checkpoint stage mismatch")
    model.load_state_dict(torch.load(run_dir/checkpoint, map_location=device, weights_only=True), strict=True)
    return model.eval(), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=("best.pt", "final.pt"), default="best.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tensor", type=Path, help="Tensor .pt after the notebook's shared preprocessing")
    parser.add_argument("--output", type=Path, default=Path("reloaded_probabilities.csv"))
    args = parser.parse_args()
    model, config = load_small_cnn(args.run_dir, checkpoint=args.checkpoint, device=args.device)
    result = {"status": "loaded", "checkpoint": args.checkpoint, "epoch": config["best_epoch"],
              "class_order": config["protocol"]["class_order"], "preprocess": config["protocol"]["preprocess"]}
    if args.tensor:
        inputs = torch.load(args.tensor, map_location="cpu", weights_only=True)
        if not isinstance(inputs, torch.Tensor) or inputs.ndim != 4 or list(inputs.shape[1:]) != [4,100,300] or not len(inputs):
            raise ValueError("Expected a nonempty already preprocessed (B,4,100,300) Tensor")
        if not torch.isfinite(inputs).all():
            raise ValueError("Nonfinite input tensor")
        outputs = []
        with torch.no_grad():
            for chunk in inputs.split(config["protocol"]["batch_size"]):
                outputs.extend(model(chunk.to(device=args.device, dtype=torch.float32)).softmax(1).cpu().tolist())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["row_index", *config["protocol"]["class_order"]])
            writer.writerows((i,*row) for i,row in enumerate(outputs))
        result.update(status="predicted", rows=len(outputs), output=str(args.output))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
