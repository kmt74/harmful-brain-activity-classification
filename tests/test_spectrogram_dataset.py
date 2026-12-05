
import numpy as np
import pandas as pd
import pytest
import torch

from hms_eeg.spectrogram_dataset import (
    make_raw_tensor,
    normalize_spectrogram,
    preprocess_spectrogram,
    SpectrogramDataset,
    make_dataloader,
)


@pytest.fixture
def synthetic_spec():

    rng = np.random.default_rng(42)

    data = {
        "time": np.arange(1, 640, 2)
    }

    for region in ["LL", "RL", "LP", "RP"]:

        for i in range(100):

            data[f"{region}_{i + 1}"] = rng.random(320)

    return pd.DataFrame(data)


def test_crop(synthetic_spec):

    x = make_raw_tensor(synthetic_spec, 40)

    assert x.shape == (4, 100, 300)

    expected = synthetic_spec.loc[
        synthetic_spec["time"] == 41, "LL_1"
    ].iloc[0]

    assert np.isclose(x[0, 0, 0], expected)


def test_odd_offset(synthetic_spec):

    x = preprocess_spectrogram(synthetic_spec, 41)

    assert x.shape == (4, 100, 300)
    assert np.isfinite(x).all()


def test_missing_values(synthetic_spec):

    synthetic_spec.loc[0, "LL_1"] = np.nan
    synthetic_spec.loc[1, "LL_1"] = np.inf
    synthetic_spec.loc[2, "LL_1"] = -1

    x = preprocess_spectrogram(synthetic_spec, 0)

    assert np.isfinite(x).all()
    assert x.dtype == np.float32

    assert x[0, 0, 0] == 0
    assert x[0, 0, 1] == 0
    assert x[0, 0, 2] == 0


def test_padding(synthetic_spec):

    df = synthetic_spec[
        synthetic_spec["time"] != 101
    ]

    raw = make_raw_tensor(df, 0)
    x = normalize_spectrogram(raw)

    assert np.isnan(raw[:, :, 50]).all()
    assert (x[:, :, 50] == 0).all()
    assert x.shape == (4, 100, 300)


def test_invalid_offset(synthetic_spec):

    with pytest.raises(ValueError):
        make_raw_tensor(synthetic_spec, -1)


def test_dataloader(synthetic_spec, tmp_path):

    synthetic_spec.to_parquet(
        tmp_path / "123.parquet",
        index=False
    )

    frame = pd.DataFrame({
        "spectrogram_id": [123, 123],
        "label_id": [1, 2],
        "spectrogram_label_offset_seconds": [0, 40],
        "expert_consensus": ["Seizure", "LPD"],
        "seizure_vote": [6, 1],
        "lpd_vote": [2, 7],
        "gpd_vote": [1, 1],
        "lrda_vote": [0, 0],
        "grda_vote": [0, 0],
        "other_vote": [1, 1]
    })

    dataset = SpectrogramDataset(frame, tmp_path)

    loader = make_dataloader(
        dataset,
        batch_size=2
    )

    batch = next(iter(loader))

    assert batch["inputs"].shape == (2, 4, 100, 300)
    assert batch["target_probs"].shape == (2, 6)

    assert torch.isfinite(batch["inputs"]).all()

    assert torch.allclose(
        batch["target_probs"].sum(dim=1),
        torch.ones(2)
    )

    assert batch["label_id"].tolist() == [1, 2]
    assert batch["consensus"].tolist() == [0, 1]
    assert batch["vote_count"].tolist() == [10, 10]

    assert torch.allclose(
        batch["target_probs"][0],
        torch.tensor([0.6, 0.2, 0.1, 0, 0, 0.1])
    )
