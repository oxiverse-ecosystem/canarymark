"""Key-derived green-list token watermark and radioactivity detector.

Implements a lightweight SynthID-Text / TRACE-style statistical watermark:
d independent rounds of key-, position-, and token-dependent red/green
partitions, collapsed via depth weights. Easy to embed into hidden canary
documents at material-release time and to detect in a suspect model's generated
text by black-box scoring with the private key (radioactivity).

The partition is a splitmix64 keyed hash of (key, round, position, token_id),
so each round behaves like an independent fair coin per token under H0.
"""

from __future__ import annotations

import numpy as np

MASK64 = (1 << 64) - 1
C_ROUND = 0x517CC1B727220A95
C_POS = 0x9E3779B97F4A7C15
C_TOK = 0xBF58476D1CE4E5B9
U32 = np.uint64(1 << 32)


def _splitmix64_np(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):  # uint64 wraparound is intentional
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def green_bit(key: int, round_idx: int,
              pos: int | np.ndarray, token_id: int | np.ndarray,
              gamma: float = 0.5) -> np.ndarray:
    """Boolean green-membership for (key, round, position, token_id)."""
    k = np.uint64(int(key) & MASK64)
    r = np.uint64((round_idx + 1) & MASK64)
    p = np.asarray(pos, dtype=np.uint64) + np.uint64(1)
    t = np.asarray(token_id, dtype=np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        h = _splitmix64_np(k ^ (r * np.uint64(C_ROUND)) ^ (p * np.uint64(C_POS)) ^ (t * np.uint64(C_TOK)))
    return (h >> np.uint64(33)) < np.uint64(int(gamma * (1 << 31)))


def depth_weights(d: int) -> np.ndarray:
    """Weights w_i proportional to d+1-i, normalized so sum(w_i) = d."""
    raw = np.arange(d, 0, -1, dtype=np.float64)
    return raw * d / raw.sum()


def green_matrix(token_ids: np.ndarray, key: int, d: int = 4,
                 gamma: float = 0.5) -> np.ndarray:
    """Return boolean array of shape (T, d): g_{t,j}(x_t) membership."""
    ids = np.asarray(token_ids, dtype=np.uint64).reshape(-1)
    t = np.arange(len(ids), dtype=np.uint64)
    return np.stack([green_bit(key, j, t, ids, gamma) for j in range(d)], axis=1)


def green_scores(token_ids: np.ndarray, key: int, d: int = 4,
                 gamma: float = 0.5) -> tuple[np.ndarray, float]:
    """Return (gbar_t, Z) where gbar_t is the depth-weighted green score per token.

    Under H0 (no watermark), E[gbar_t] = gamma and Z ~ approx N(0, 1).
    At gamma=0.5 this matches the TRACE statistic Z = (mean(gbar) - 0.5) * sqrt(4 * d_eff * |S|).
    """
    g = green_matrix(token_ids, key, d, gamma).astype(np.float64)
    w = depth_weights(d)
    gbar = (g * w).sum(axis=1) / d
    d_eff = d * d / float(np.sum(w * w))
    var = gamma * (1 - gamma) / (d_eff * max(1, len(gbar)))
    z = float((gbar.mean() - gamma) / np.sqrt(var))
    return gbar, z


def select_high_entropy(entropies: np.ndarray, quantile: float = 0.3) -> np.ndarray:
    """Boolean mask keeping the top `quantile` fraction of token entropies."""
    e = np.asarray(entropies, dtype=np.float64)
    if len(e) == 0:
        return np.zeros(0, dtype=bool)
    n = max(1, int(round(len(e) * quantile)))
    idx = np.argpartition(-e, n - 1)[:n]
    mask = np.zeros(len(e), dtype=bool)
    mask[idx] = True
    return mask
