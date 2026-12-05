"""Experimental vote-aware KL + gated hard CE/focal objective.

KL remains the validation/early-stopping metric. Coefficients are starting values,
not fitted HMS results. Adding hard-label terms changes the optimum away from the
vote distribution; their benefit must be checked on validation, never assumed.
"""
import math

import torch
from torch.nn import functional as F


HYBRID_LOSS_CONFIG = {
    "name": "kl_gated_hard_ce_focal_v1",
    "kl_weight": 1., "hard_ce_weight": .1, "focal_weight": .05,
    "focal_gamma": 2., "min_consensus_probability": .8, "min_votes": 10,
    "auxiliary_reduction": "mean_over_entire_batch",
    "soft_ce_role": "diagnostic_only_same_gradient_as_kl",
}


def hybrid_loss_components(logits, target_probs, consensus, vote_count, *, config=None):
    cfg = dict(HYBRID_LOSS_CONFIG if config is None else config)
    if set(cfg) != set(HYBRID_LOSS_CONFIG) or cfg["name"] != HYBRID_LOSS_CONFIG["name"]:
        raise ValueError("Unknown hybrid loss configuration")
    for key in ("kl_weight", "hard_ce_weight", "focal_weight", "focal_gamma", "min_consensus_probability", "min_votes"):
        if not math.isfinite(float(cfg[key])):
            raise ValueError("Loss settings must be finite")
    if (cfg["kl_weight"] != 1 or min(cfg["hard_ce_weight"], cfg["focal_weight"], cfg["focal_gamma"]) < 0
            or not 0 <= cfg["min_consensus_probability"] <= 1 or cfg["min_votes"] < 1
            or int(cfg["min_votes"]) != cfg["min_votes"]
            or cfg["auxiliary_reduction"] != "mean_over_entire_batch"
            or cfg["soft_ce_role"] != "diagnostic_only_same_gradient_as_kl"):
        raise ValueError("Invalid hybrid loss settings")
    if logits.ndim != 2 or logits.shape[1] != 6 or logits.shape != target_probs.shape or not len(logits):
        raise ValueError("Expected matching nonempty (B,6) logits and targets")
    q = target_probs.detach().float()
    if (not torch.isfinite(logits).all() or not torch.isfinite(q).all() or (q < 0).any()
            or not torch.allclose(q.sum(1), torch.ones(len(q), device=q.device), atol=1e-5)):
        raise ValueError("Invalid logits or vote probabilities")
    if consensus.shape != (len(q),) or consensus.dtype != torch.long:
        raise ValueError("Consensus must be a long vector of class indices")
    if ((consensus < 0) | (consensus >= 6)).any():
        raise ValueError("Consensus outside 0..5")
    if vote_count.shape != (len(q),) or not torch.isfinite(vote_count).all() or (vote_count < 1).any():
        raise ValueError("Vote counts must be positive finite values")
    if not torch.equal(vote_count, vote_count.round()):
        raise ValueError("Vote counts must be integer counts")
    logp = F.log_softmax(logits.float(), dim=1)
    kl = F.kl_div(logp, q, reduction="batchmean")
    soft_ce = -(q * logp).sum(1).mean()
    log_pt = logp.gather(1, consensus[:, None]).squeeze(1)
    agreement = q.gather(1, consensus[:, None]).squeeze(1)
    gate = (agreement >= cfg["min_consensus_probability"]) & (vote_count >= cfg["min_votes"])
    mask = gate.to(logp.dtype)
    # Divide by B, not the number of gated samples: rare gated examples must not
    # acquire arbitrarily large batch-dependent weight. Focal p_t is NOT detached.
    hard_ce = (-log_pt * mask).mean()
    focal = (-((1 - log_pt.exp()).clamp_min(0) ** cfg["focal_gamma"]) * log_pt * mask).mean()
    total = kl + cfg["hard_ce_weight"] * hard_ce + cfg["focal_weight"] * focal
    if not torch.isfinite(total):
        raise ValueError("Nonfinite hybrid training objective")
    return {"loss": total, "kl": kl, "soft_ce": soft_ce, "hard_ce_gated": hard_ce,
            "focal_gated": focal, "gate_fraction": mask.mean()}
