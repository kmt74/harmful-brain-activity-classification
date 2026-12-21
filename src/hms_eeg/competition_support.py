"""V7 common features and generic model/submission helpers. No training on import."""
from collections import OrderedDict
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from .constants import VOTE_COLUMNS
from .targets import normalized_votes, consensus_indices
from .spectrogram_dataset import make_raw_tensor, normalize_spectrogram, make_dataloader
from .phase2_data import Phase2EEGDataset
from .phase2_models import PHASE2_MODEL_NAMES, build_phase2_model


V7_MODEL_NAMES = ("small_cnn", "resnet18", "efficientnet_b0", "tf_efficientnetv2_b3", "convnext_tiny", "efficientnet_b2")


def competition_input(spec, offset, representation="full_plus_center"):
    raw = make_raw_tensor(spec, float(offset))
    full = normalize_spectrogram(raw)
    if representation == "full":
        return torch.from_numpy(full)
    if representation != "full_plus_center":
        raise ValueError("Unknown input representation")
    # ~50 seconds at the centre, normalized independently; same time/frequency
    # orientation as the full 600-second context. No synthetic EEG modality.
    begin = (raw.shape[-1] - 25) // 2
    centre = normalize_spectrogram(raw[:, :, begin:begin + 25])
    centre = F.interpolate(torch.from_numpy(centre)[None], size=(100, 300),
                           mode="bilinear", align_corners=False)[0]
    inputs = torch.cat((torch.from_numpy(full), centre), dim=0)
    if inputs.shape != (8, 100, 300) or not torch.isfinite(inputs).all():
        raise ValueError("Invalid multiscale spectrogram")
    return inputs


def mask_spectrogram(inputs, *, probability=.5, max_time=30, max_frequency=10):
    """Train-only feature-grid masks, synchronized across regions/views.

    Masking zeros in standardized inputs does not represent missing raw EEG.
    """
    x = inputs.clone()
    if torch.rand(()) < probability and max_time > 0:
        width = int(torch.randint(1, min(max_time, x.shape[-1]) + 1, ()).item())
        start = int(torch.randint(0, x.shape[-1] - width + 1, ()).item())
        x[:, :, start:start + width] = 0
    if torch.rand(()) < probability and max_frequency > 0:
        width = int(torch.randint(1, min(max_frequency, x.shape[-2]) + 1, ()).item())
        start = int(torch.randint(0, x.shape[-2] - width + 1, ()).item())
        x[:, start:start + width, :] = 0
    return x


class V7SpectrogramDataset(Dataset):
    """Train/val/test feature parity, with a bounded per-worker Parquet LRU."""
    def __init__(self, frame, spec_dir, *, protocol, training=False, competition=False):
        self.frame = frame.reset_index(drop=True).copy()
        self.spec_dir, self.protocol = Path(spec_dir), protocol
        self.training, self.competition = training, competition
        self.cache = OrderedDict()
        if competition:
            if training or frame.empty or frame.eeg_id.duplicated().any():
                raise ValueError("Competition inference needs unique nonempty eeg_id and no augmentation")
        else:
            if frame.empty or frame.label_id.duplicated().any():
                raise ValueError("Expected nonempty unique label_id")
            self.q = normalized_votes(self.frame).astype(np.float32)
            self.y = consensus_indices(self.frame.expert_consensus)
            self.votes = self.frame[list(VOTE_COLUMNS)].sum(1).to_numpy(dtype=np.int64)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        try:
            return self._get_item(index)
        except Exception as error:
            row = self.frame.iloc[index]
            raise RuntimeError(f"Spectrogram sample failed: label_id={row.get('label_id', 'test')}, "
                f"eeg_id={row.eeg_id}, spectrogram_id={row.spectrogram_id}, "
                f"offset={row.get('spectrogram_label_offset_seconds', 0.)}, training={self.training}") from error

    def _get_item(self, index):
        row = self.frame.iloc[index]
        spec_id = int(row.spectrogram_id)
        if spec_id not in self.cache:
            self.cache[spec_id] = pd.read_parquet(self.spec_dir / f"{spec_id}.parquet")
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
        self.cache.move_to_end(spec_id)
        offset = float(row.get("spectrogram_label_offset_seconds", 0.))
        x = competition_input(self.cache[spec_id], offset, self.protocol["representation"])
        if self.training and self.protocol["augmentation"]["enabled"]:
            cfg = self.protocol["augmentation"]
            x = mask_spectrogram(x, probability=cfg["probability"], max_time=cfg["max_time"],
                                 max_frequency=cfg["max_frequency"])
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite input: spectrogram_id={spec_id}")
        if self.competition:
            return {"inputs": x, "eeg_id": int(row.eeg_id)}
        return {"inputs": x, "target_probs": torch.from_numpy(self.q[index]),
                "consensus": torch.tensor(self.y[index], dtype=torch.long),
                "vote_count": torch.tensor(self.votes[index], dtype=torch.long),
                "label_id": torch.tensor(int(row.label_id), dtype=torch.long)}


class V7SmallCNN(nn.Module):
    def __init__(self, in_chans=8, dropout=.2):
        super().__init__()
        layers = []
        for a, b in zip((in_chans, 16, 32), (16, 32, 64)):
            layers.extend([nn.Conv2d(a, b, 3, padding=1, bias=False), nn.GroupNorm(4, b),
                           nn.ReLU(inplace=True), nn.MaxPool2d(2)])
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(64, 6))

    def forward(self, inputs):
        return self.head(self.pool(self.features(inputs)).flatten(1))


def build_competition_model(name, protocol, *, pretrained=False):
    if name in ("eeg_to_image_b3", "cwt_b3", "cnn_squeezeformer"):
        return build_phase2_model(name, protocol, pretrained=pretrained)
    if name not in V7_MODEL_NAMES:
        raise ValueError(f"Unsupported backbone: {name}")
    if name == "small_cnn":
        model = V7SmallCNN(protocol["input_shape"][0], protocol["dropout"])
        model._hms_backbone = {"library": "torch", "pretrained_loaded": False, "architecture": name}
        return model
    try:
        import timm
    except ImportError as exc:
        raise ImportError("Cần timm tương thích với torch/torchvision. Cài trong phiên train hoặc gắn wheel offline cho phiên submit.") from exc
    registered = "tf_efficientnetv2_b3.in1k" if name == "tf_efficientnetv2_b3" else name
    model = timm.create_model(registered, pretrained=bool(pretrained),
        in_chans=protocol["input_shape"][0], num_classes=6, drop_rate=protocol["dropout"])
    model._hms_backbone = {"library": "timm", "version": timm.__version__, "architecture": registered,
        "pretrained_loaded": bool(pretrained), "pretrained_tag": getattr(model, "pretrained_cfg", {}).get("tag")}
    return model


def stage_rows(frame, stage):
    """V7 has one development validation set, no permanently held-out internal test."""
    if stage == "development":
        return frame[frame.fold.ne(1)].copy(), frame[frame.fold.eq(1)].copy()
    if stage == "final":
        return frame.copy(), None
    raise ValueError("Unknown training stage")


def v7_loader(frame, spec_dir, protocol, *, training, competition=False, num_workers=0, seed=42):
    dataset = Phase2EEGDataset if protocol.get("input_kind", "kaggle_spec") != "kaggle_spec" else V7SpectrogramDataset
    ds = dataset(frame, spec_dir, protocol=protocol, training=training, competition=competition)
    return make_dataloader(ds, batch_size=protocol["batch_size"], shuffle=training,
                           num_workers=num_workers, seed=seed)


def check_submission(frame, expected_ids):
    expected_ids = np.asarray(expected_ids)
    if list(frame.columns) != ["eeg_id", *VOTE_COLUMNS] or frame.eeg_id.duplicated().any():
        raise ValueError("Submission schema or duplicate EEG IDs")
    if len(frame) != len(expected_ids) or set(frame.eeg_id) != set(expected_ids):
        raise ValueError("Missing/extra submission EEG IDs")
    p = frame[list(VOTE_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-5):
        raise ValueError("Invalid submission probabilities")
    return frame.set_index("eeg_id").loc[expected_ids].reset_index()


def mean_submission(frames, expected_ids, weights=None):
    aligned = [check_submission(f, expected_ids) for f in frames]
    if not aligned:
        raise ValueError("No submissions to combine")
    weights = np.ones(len(aligned)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (len(aligned),) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid ensemble weights")
    weights = weights / weights.sum()
    p = sum(w * f[list(VOTE_COLUMNS)].to_numpy() for w, f in zip(weights, aligned))
    p /= p.sum(1, keepdims=True)
    result = pd.DataFrame(p, columns=VOTE_COLUMNS)
    result.insert(0, "eeg_id", expected_ids)
    return check_submission(result, expected_ids)


def submit_full_runs(run_dirs, metadata, spec_dir, output, *, device="cpu", num_workers=0, weights=None):
    """Inference only. Never downloads pretrained weights or opens training labels."""
    frames, evidence = [], []
    for raw_path in run_dirs:
        run = Path(raw_path)
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if (config.get("stage") != "final" or not config.get("completed")
                or config.get("training_scope") != "all_labeled_rows"
                or config.get("train_rows") != config.get("labeled_rows")):
            raise ValueError("Submit mode requires completed full-data fit, not a validation checkpoint")
        protocol = config["protocol"]
        if not protocol["version"].startswith("hms-competition-v7"):
            raise ValueError("Expected v7 full-data checkpoint")
        expected_channels = 8 if protocol["representation"] == "full_plus_center" else 4
        if (protocol["class_order"] != list(VOTE_COLUMNS)
                or protocol["representation"] not in {"full", "full_plus_center"}
                or protocol["input_shape"] != [expected_channels, 100, 300]):
            raise ValueError("Incompatible saved input/class order")
        manifest = json.loads((run / "artifact_manifest.json").read_text())
        for name in ("config.json", "final.pt"):
            actual = hashlib.sha256((run / name).read_bytes()).hexdigest()
            if manifest["files"][name]["sha256"] != actual:
                raise ValueError(f"Checkpoint/config hash mismatch: {name}")
        model = build_competition_model(config["model_name"], protocol, pretrained=False).to(device)
        if hashlib.sha256(str(model).encode()).hexdigest() != config["model_signature"]:
            raise ValueError("Architecture/library differs from saved full fit")
        model.load_state_dict(torch.load(run / "final.pt", map_location=device, weights_only=True), strict=True)
        model.eval()
        loader = v7_loader(metadata, spec_dir, protocol, training=False, competition=True, num_workers=num_workers)
        ids, values = [], []
        with torch.inference_mode():
            for batch in loader:
                logits = model(batch["inputs"].to(device))
                if logits.shape != (len(batch["eeg_id"]), 6) or not torch.isfinite(logits).all():
                    raise ValueError("Invalid inference logits")
                ids.extend(batch["eeg_id"].tolist()); values.append(logits.float().softmax(1).cpu().numpy())
        prediction = pd.DataFrame(np.concatenate(values), columns=VOTE_COLUMNS)
        prediction.insert(0, "eeg_id", ids)
        frames.append(check_submission(prediction, metadata.eeg_id.to_numpy()))
        evidence.append({"model": config["model_name"], "checkpoint_sha256": hashlib.sha256((run / "final.pt").read_bytes()).hexdigest(),
                         "trained_rows": config["train_rows"], "epochs": config["best_epoch"],
                         "protocol": protocol["version"]})
        del model, loader; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    result = mean_submission(frames, metadata.eeg_id.to_numpy(), weights)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    (output.parent / "submission_manifest.json").write_text(json.dumps({"rows": len(result), "models": evidence,
        "ensemble_weights": None if weights is None else np.asarray(weights, dtype=float).tolist(),
        "test_labels_used": False, "pretrained_downloaded": False,
        "scope": "public_example_only" if len(metadata) == 1 else "competition_test_rows_supplied_by_kaggle"}, indent=2), encoding="utf-8")
    return result
