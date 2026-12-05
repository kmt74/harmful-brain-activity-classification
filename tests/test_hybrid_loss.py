"""Numerical/gradient checks using literal logits only; never constructs a model."""
import copy

import pytest
import torch
from torch.nn import functional as F

from hms_eeg.losses import HYBRID_LOSS_CONFIG, hybrid_loss_components
from hms_eeg import shared_protocol as shared


def inputs():
    logits = torch.tensor([[.2, -.1, .3, 0., .1, -.3], [.1, .2, .3, -.2, 0., .1]], requires_grad=True)
    q = torch.tensor([[.9, .1, 0., 0., 0., 0.], [.4, .3, .2, .1, 0., 0.]])
    return logits, q, torch.tensor([0, 0]), torch.tensor([20, 10])


def test_hybrid_matches_manual_formula_and_keeps_soft_ce_diagnostic():
    z, q, y, votes = inputs()
    result = hybrid_loss_components(z, q, y, votes)
    lp = z.log_softmax(1)
    kl = F.kl_div(lp, q, reduction="batchmean")
    ce = -lp[0, 0] / 2
    focal = -(1 - lp[0, 0].exp()) ** 2 * lp[0, 0] / 2
    expected = kl + .1 * ce + .05 * focal
    assert torch.allclose(result["loss"], expected)
    assert result["gate_fraction"] == .5
    assert torch.allclose(result["hard_ce_gated"], ce)
    assert torch.allclose(result["focal_gated"], focal)
    g1 = torch.autograd.grad(result["loss"], z, retain_graph=True)[0]
    g2 = torch.autograd.grad(expected, z, retain_graph=True)[0]
    assert torch.allclose(g1, g2) and torch.isfinite(g1).all()
    # Adding KL and normalized soft CE would not add a new gradient direction.
    assert torch.allclose(torch.autograd.grad(result["soft_ce"], z, retain_graph=True)[0],
                          torch.autograd.grad(result["kl"], z)[0], atol=1e-7)


def test_uncertain_or_low_vote_targets_get_only_kl():
    z, q, y, votes = inputs()
    votes[0] = 3
    r = hybrid_loss_components(z, q, y, votes)
    assert r["gate_fraction"] == 0
    assert r["hard_ce_gated"] == 0 and r["focal_gated"] == 0
    assert torch.allclose(r["loss"], shared.kl_loss(z, q))
    r["loss"].backward()
    assert torch.isfinite(z.grad).all()


def test_consensus_probability_not_max_probability_controls_gate():
    z, q, y, votes = inputs()
    y[0] = 1
    r = hybrid_loss_components(z, q, y, votes)
    assert r["gate_fraction"] == 0  # q.max is .9, but consensus q is only .1.


def test_focal_gamma_zero_is_hard_ce_and_extreme_logits_are_finite():
    z, q, y, votes = inputs()
    cfg = {**HYBRID_LOSS_CONFIG, "focal_gamma": 0.}
    r = hybrid_loss_components(z, q, y, votes, config=cfg)
    assert torch.equal(r["focal_gated"], r["hard_ce_gated"])
    z = torch.tensor([[-10000., 10000., 0., 0., 0., 0.]], requires_grad=True)
    r = hybrid_loss_components(z, q[:1], y[:1], votes[:1])
    r["loss"].backward()
    assert torch.isfinite(r["loss"]) and torch.isfinite(z.grad).all()


def test_auxiliary_zero_weights_reduce_exactly_to_kl():
    z, q, y, votes = inputs()
    cfg = {**HYBRID_LOSS_CONFIG, "hard_ce_weight": 0., "focal_weight": 0.}
    r = hybrid_loss_components(z, q, y, votes, config=cfg)
    assert torch.equal(r["loss"], r["kl"])


@pytest.mark.parametrize("change", ["bad_q", "bad_votes", "bad_class", "bad_config"])
def test_hybrid_rejects_bad_inputs(change):
    z, q, y, votes = inputs(); cfg = copy.deepcopy(HYBRID_LOSS_CONFIG)
    if change == "bad_q": q[0] *= 2
    if change == "bad_votes": votes[0] = 0
    if change == "bad_class": y[0] = 6
    if change == "bad_config": cfg["hard_ce_weight"] = -1
    with pytest.raises(ValueError): hybrid_loss_components(z, q, y, votes, config=cfg)


def test_hybrid_protocol_is_distinct_and_can_restore_kl(monkeypatch):
    monkeypatch.setattr(shared, "PROTOCOL", copy.deepcopy(shared.LEGACY_PROTOCOL_V5))
    shared.use_protocol_v6_hybrid()
    assert shared.PROTOCOL["loss"]["name"] == HYBRID_LOSS_CONFIG["name"]
    assert shared.PROTOCOL["early_stopping"]["monitor"] == "val_kl"
    assert shared.PROTOCOL["validation_metric"].startswith("unweighted_mean_KL")
    shared.use_protocol_v6()
    assert isinstance(shared.PROTOCOL["loss"], str) and "validation_metric" not in shared.PROTOCOL
