"""Statistically valid hypothesis tests for training-data proof.

The core guarantee follows the randomization argument of Wei et al. (ACL 2024),
Zhang et al. (2025) and Li et al. (2025): K candidate watermarks are sampled
i.i.d. from a key-derived space, one is published, K-1 are never released.
Under H0 (model not trained on the published watermark), the published candidate
is exchangeable with the counterfactuals, so its rank is uniform over {1..K}.
No knowledge of the model's training set, architecture, or scoring distribution
is needed to bound the false positive rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class RankResult:
    scores: np.ndarray
    published_index: int
    observed: float
    rank: int                 # 1 = highest score
    p_value: float            # exact randomization p-value <= 1.0
    n_candidates: int
    margin: float             # observed - best counterfactual score

    def to_dict(self) -> dict:
        return {
            "published_index": self.published_index,
            "observed": self.observed,
            "rank": self.rank,
            "p_value": self.p_value,
            "n_candidates": self.n_candidates,
            "margin": self.margin,
            "scores": self.scores.tolist(),
        }


def rank_test(scores: list[float] | np.ndarray, published_index: int,
              higher_is_better: bool = True) -> RankResult:
    """Exact key-randomization p-value against K-1 held-out counterfactuals.

    p = #{candidates at least as extreme as published} / K.
    For a rank-1 result p = 1/K; with K=100, p=0.01 (FPR <= 1%).
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError("need at least 2 candidate scores")
    if not (0 <= published_index < len(arr)):
        raise ValueError("published_index out of range")
    obs = arr[published_index]
    cmp = arr >= obs if higher_is_better else arr <= obs
    count = int(np.count_nonzero(cmp))
    p = count / len(arr)
    order = np.argsort(-arr if higher_is_better else arr, kind="stable")
    rank = int(np.where(order == published_index)[0][0]) + 1
    others = np.delete(arr, published_index)
    best_cf = float(np.max(others) if higher_is_better else np.min(others))
    margin = (obs - best_cf) if higher_is_better else (best_cf - obs)
    return RankResult(arr, published_index, float(obs), rank, p, len(arr), margin)


def loss_z_test(target_loss: float, counterfactual_losses: list[float] | np.ndarray) -> tuple[float, float]:
    """Left-tailed z-test for gray-box canary memorization (Zhang et al. 2025).

    Returns (z, p) where a strongly negative z means the published canary has
    much lower loss than held-out counterfactual canaries.
    """
    cf = np.asarray(counterfactual_losses, dtype=float)
    if len(cf) < 2:
        raise ValueError("need at least 2 counterfactual losses")
    sd = float(np.std(cf, ddof=1))
    if sd < 1e-12:
        return (-math.inf if target_loss < float(np.mean(cf)) else 0.0), (0.0 if target_loss < float(np.mean(cf)) else 1.0)
    z = (target_loss - float(np.mean(cf))) / sd
    return z, float(norm.cdf(z))


def combined_bonferroni(p_values: list[float]) -> float:
    """Valid combined p-value for dependent tests: min(p_i) * n, capped at 1."""
    if not p_values:
        return 1.0
    return min(1.0, min(p_values) * len(p_values))


def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial regurgitation rate."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
