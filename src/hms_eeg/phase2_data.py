"""Phase 2 EEG adapters. Pure signal processing; no models or training on import.

50 s is context for the centrally annotated 10 s, not fifty seconds of one
unchanging event. Training windows always use their own metadata offset.
"""
from collections import OrderedDict
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from scipy.signal import butter, sosfiltfilt, resample_poly, fftconvolve

from .constants import VOTE_COLUMNS
from .targets import normalized_votes, consensus_indices


BIPOLAR_PAIRS = (
    ("Fp1", "F7"), ("F7", "T3"), ("T3", "T5"), ("T5", "O1"),
    ("Fp2", "F8"), ("F8", "T4"), ("T4", "T6"), ("T6", "O2"),
    ("Fp1", "F3"), ("F3", "C3"), ("C3", "P3"), ("P3", "O1"),
    ("Fp2", "F4"), ("F4", "C4"), ("C4", "P4"), ("P4", "O2"),
)
EEG_CHANNELS = tuple(dict.fromkeys(c for pair in BIPOLAR_PAIRS for c in pair))
RAW_RECIPE = {
    "version": "hms-phase2-raw-v1", "sample_rate": 200, "seconds": 50,
    "annotation_seconds": [20, 30], "pairs": [list(p) for p in BIPOLAR_PAIRS],
    "filter": {"kind": "Butterworth-sos-zero-phase", "order": 3, "band_hz": [.5, 45.]},
    "missing": "interpolate-within-window;all-missing-electrode-zero;never-drop-eval-row",
    "clip_uv": 1024., "waveform_scale_uv": 128.,
    "cwt": {"version": "morlet-w0-6-power-v1", "sample_rate": 100,
            "frequency_hz": [.5, 40.], "bins": 64, "time_bins": 300,
            "storage_precision": "float16-roundtrip-on-all-paths",
            "groups": ["LL", "RL", "LP", "RP"], "padding": "reflect-9-seconds"},
}


def eeg_window_bounds(length, offset_seconds=None, *, competition=False):
    size = 10_000
    if competition and offset_seconds is None:
        start = (int(length) - size) // 2
    else:
        if offset_seconds is None or not np.isfinite(float(offset_seconds)) or float(offset_seconds) < 0:
            raise ValueError("Training EEG requires a finite nonnegative row-specific offset")
        sample = float(offset_seconds) * 200
        start = round(sample)
        if abs(start - sample) > .01:
            raise ValueError("EEG offset is not aligned to the 200 Hz sample grid")
    if start < 0 or start + size > length:
        raise ValueError(f"EEG window [{start},{start+size}) outside recording of {length} samples")
    return start, start + size


def preprocess_eeg(eeg, offset_seconds=None, *, competition=False, recipe=None):
    recipe = RAW_RECIPE if recipe is None else recipe
    start, end = eeg_window_bounds(len(eeg), offset_seconds, competition=competition)
    segment = eeg.iloc[start:end]
    electrodes, missing, fractions = {}, [], []
    grid = np.arange(end-start)
    for channel in EEG_CHANNELS:
        x = (segment[channel].to_numpy(dtype=np.float64, copy=True) if channel in segment
             else np.full(end-start, np.nan))
        valid = np.isfinite(x)
        fractions.append(float(1-valid.mean()))
        if not valid.any():
            x = np.zeros_like(x); missing.append(channel)
        elif not valid.all():
            x = np.interp(grid, grid[valid], x[valid])
        electrodes[channel] = x
    values = np.stack([electrodes[a]-electrodes[b] for a,b in BIPOLAR_PAIRS])
    filt = recipe["filter"]
    sos = butter(filt["order"], filt["band_hz"], btype="bandpass", fs=200, output="sos")
    values = sosfiltfilt(sos, values, axis=-1)
    values = np.clip(values, -recipe["clip_uv"], recipe["clip_uv"]).astype(np.float32)
    if values.shape != (16, 10_000) or not np.isfinite(values).all():
        raise ValueError("Invalid preprocessed EEG")
    quality = {"start_sample": start, "end_sample": end, "missing_channels": missing,
               "invalid_electrode_fraction": float(np.mean(fractions)),
               "flat_bipolar_channels": int((values.std(axis=1)<1e-6).sum())}
    return values, quality


def morlet_power(x, frequencies, *, sample_rate=100, w0=6.):
    """Explicit complex Morlet correlation, unit-energy scale normalization.

    This is our documented CWT implementation, not Sony's original code.
    Process one frequency at a time to bound memory. Reflect context reduces
    edge artefacts but does not make coefficients near an edge fully reliable.
    """
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("CWT expects finite channels x time")
    result = []
    pad = 9 * sample_rate
    padded = np.pad(x, ((0,0),(pad,pad)), mode="reflect")
    for frequency in frequencies:
        if not 0 < frequency < sample_rate/2:
            raise ValueError("CWT frequency outside Nyquist interval")
        scale = w0 * sample_rate / (2*np.pi*frequency)
        t = np.arange(-int(np.ceil(4.5*scale)), int(np.ceil(4.5*scale))+1)
        wavelet = (np.pi**(-.25)/np.sqrt(scale) * np.exp(-.5*(t/scale)**2)
                   * np.exp(1j*w0*t/scale)).astype(np.complex64)
        transformed = fftconvolve(padded, np.conj(wavelet[::-1])[None], mode="same", axes=-1)
        power = np.abs(transformed[:,pad:pad+x.shape[-1]])**2
        result.append(power.astype(np.float32))
    return np.stack(result, axis=1)


def cwt_image(values, *, recipe=None):
    recipe = RAW_RECIPE if recipe is None else recipe
    cfg = recipe["cwt"]
    down = resample_poly(values, 1, 2, axis=-1).astype(np.float32)
    frequencies = np.geomspace(*cfg["frequency_hz"], cfg["bins"])
    # Four regional chains. Average power, not signed waveform (which can cancel).
    groups = []
    for group in down.reshape(4,4,-1):
        power = morlet_power(group, frequencies, sample_rate=cfg["sample_rate"]).mean(axis=0)
        # Area pooling covers all 50 s; no CWT interval is assigned a new label.
        bounds = np.linspace(0, power.shape[-1], cfg["time_bins"]+1).astype(int)
        pooled = np.stack([power[:,a:b].mean(axis=1) for a,b in zip(bounds[:-1],bounds[1:])], axis=1)
        image = np.log1p(pooled)
        image = np.minimum(image, np.quantile(image, .995))
        image = (image-image.mean()) / max(float(image.std()), 1e-6)
        groups.append(image.astype(np.float32))
    result = np.stack(groups)
    if result.shape != (4,64,300) or not np.isfinite(result).all():
        raise ValueError("Invalid CWT image")
    # Identical cached/noncached and train/inference numerics.
    return torch.from_numpy(result.astype(np.float16).astype(np.float32))


def augment_phase2(x, kind, augmentation):
    x = x.clone()
    if not augmentation.get("enabled", False): return x
    if kind == "cwt":
        if torch.rand(()) < .5:
            width = int(torch.randint(1, 25, ()).item())
            begin = int(torch.randint(0, x.shape[-1]-width+1, ()).item())
            x[...,begin:begin+width] = 0
        if torch.rand(()) < .5:
            width = int(torch.randint(1, 7, ()).item())
            begin = int(torch.randint(0, x.shape[-2]-width+1, ()).item())
            x[:,begin:begin+width] = 0
    else:
        # Small amplitude scaling; no time shifts that would move the labelled centre.
        x *= .9 + .2*torch.rand(())
    return x


class Phase2EEGDataset(Dataset):
    def __init__(self, frame, eeg_dir, *, protocol, training=False, competition=False):
        self.frame = frame.reset_index(drop=True).copy()
        self.eeg_dir, self.protocol = Path(eeg_dir), protocol
        self.training, self.competition = training, competition
        self.cache = OrderedDict()
        if frame.empty or (competition and (training or frame.eeg_id.duplicated().any())):
            raise ValueError("Invalid or duplicate competition EEG rows")
        if not competition:
            if frame.label_id.duplicated().any() or "eeg_label_offset_seconds" not in frame:
                raise ValueError("Need unique labels and EEG offsets")
            self.q = normalized_votes(self.frame).astype(np.float32)
            self.y = consensus_indices(self.frame.expert_consensus)
            self.votes = self.frame[list(VOTE_COLUMNS)].sum(1).to_numpy(dtype=np.int64)

    def __len__(self): return len(self.frame)

    def item_with_quality(self, index):
        row = self.frame.iloc[index]; eeg_id = int(row.eeg_id)
        kind=self.protocol["input_kind"]; source=self.eeg_dir/f"{eeg_id}.parquet"
        offset=row.get("eeg_label_offset_seconds",None)
        cache_file=None; x=None; quality={"feature_cache_hit":False}
        cache_dir=self.protocol.get("cwt_cache_dir")
        if kind=="cwt" and cache_dir:
            stat=source.stat()
            signature={"path":str(source.resolve()),"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns,
                "offset":None if offset is None else float(offset),"competition":self.competition,
                "raw_recipe":self.protocol["raw_recipe"]}
            key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
            cache_file=Path(cache_dir)/key[:2]/(key[:32]+".npy")
            if cache_file.is_file():
                cached=np.load(cache_file,allow_pickle=False)
                if cached.shape!=(4,64,300) or not np.isfinite(cached).all():
                    raise ValueError("Corrupted CWT cache; remove the named cache file and retry: "+str(cache_file))
                x=torch.from_numpy(cached.astype(np.float32));quality={"feature_cache_hit":True}
        if x is None:
            x,quality=self._compute_input(eeg_id,offset,kind)
            if cache_file is not None:
                cache_file.parent.mkdir(parents=True,exist_ok=True)
                # Keep reserve for checkpoints. Cache is optional; low space never drops samples.
                if shutil.disk_usage(cache_file.parent).free>1024**3:
                    temporary=cache_file.with_suffix(f".{os.getpid()}.tmp")
                    with temporary.open("wb") as stream:np.save(stream,x.numpy().astype(np.float16),allow_pickle=False)
                    temporary.replace(cache_file)
        if self.training: x = augment_phase2(x, kind, self.protocol["augmentation"])
        if list(x.shape)!=self.protocol["input_shape"] or not torch.isfinite(x).all():
            raise ValueError("EEG adapter shape/finite check failed")
        item = {"inputs":x}
        if self.competition: item["eeg_id"] = eeg_id
        else:
            item.update(target_probs=torch.from_numpy(self.q[index]),
                consensus=torch.tensor(self.y[index],dtype=torch.long),
                vote_count=torch.tensor(self.votes[index],dtype=torch.long),
                label_id=torch.tensor(int(row.label_id),dtype=torch.long))
        return item, quality

    def _compute_input(self,eeg_id,offset,kind):
        if eeg_id not in self.cache:
            self.cache[eeg_id] = pd.read_parquet(self.eeg_dir/f"{eeg_id}.parquet")
            # Bounded LRU per worker, plus a byte cap for unusually long recordings.
            while len(self.cache)>2 or (len(self.cache)>1 and sum(
                int(v.memory_usage(deep=True).sum()) for v in self.cache.values())>128*1024**2):
                self.cache.popitem(last=False)
        self.cache.move_to_end(eeg_id)
        values, quality = preprocess_eeg(self.cache[eeg_id], offset,
            competition=self.competition, recipe=self.protocol["raw_recipe"])
        x = cwt_image(values, recipe=self.protocol["raw_recipe"]) if kind=="cwt" else torch.from_numpy(
            values/self.protocol["raw_recipe"]["waveform_scale_uv"])
        quality["feature_cache_hit"]=False
        return x,quality

    def __getitem__(self, index):
        try: return self.item_with_quality(index)[0]
        except Exception as error:
            row=self.frame.iloc[index]
            raise RuntimeError(f"EEG sample failed: label_id={row.get('label_id','test')}, "
                f"eeg_id={row.eeg_id}, offset={row.get('eeg_label_offset_seconds','test-centre')}, "
                f"kind={self.protocol['input_kind']}") from error
