"""TensorFlow implementations of the CanaryMark scoring kernels.

TensorFlow >= 2.11 has no native CUDA support on Windows (CPU only), so PyTorch
is the recommended training/auditing backend here. This module provides the
equivalent TensorFlow kernels for cross-framework verification and for users
deploying TF models on Linux/WSL2.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import tensorflow as tf

from ..green import C_POS, C_ROUND, C_TOK, MASK64, depth_weights


def _u64(v: int) -> tf.Tensor:
    return tf.constant(int(v) & MASK64, dtype=tf.uint64)


def _tf_splitmix64(x: tf.Tensor) -> tf.Tensor:
    x = x + _u64(0x9E3779B97F4A7C15)
    x = tf.bitwise.bitwise_xor(x, tf.bitwise.right_shift(x, _u64(30))) * _u64(0xBF58476D1CE4E5B9)
    x = tf.bitwise.bitwise_xor(x, tf.bitwise.right_shift(x, _u64(27))) * _u64(0x94D049BB133111EB)
    return tf.bitwise.bitwise_xor(x, tf.bitwise.right_shift(x, _u64(31)))


def tf_green_bit(key: int, round_idx: int, pos: tf.Tensor,
                 tok: tf.Tensor, gamma: float = 0.5) -> tf.Tensor:
    """TensorFlow equivalent of canarymark.green.green_bit."""
    k = _u64(key)
    r = _u64(round_idx + 1) * _u64(C_ROUND)
    p = (tf.cast(pos, tf.uint64) + _u64(1)) * _u64(C_POS)
    t = (tf.cast(tok, tf.uint64) + _u64(1)) * _u64(C_TOK)
    h = _tf_splitmix64(tf.bitwise.bitwise_xor(tf.bitwise.bitwise_xor(k, r),
                                              tf.bitwise.bitwise_xor(p, t)))
    return tf.bitwise.right_shift(h, _u64(33)) < _u64(int(gamma * (1 << 31)))


def tf_mean_nll_from_logits(logits: tf.Tensor, target_ids: tf.Tensor,
                            mask: tf.Tensor) -> tf.Tensor:
    """Mean per-token NLL for each row of a padded batch (TF native ops)."""
    logits = tf.cast(logits, tf.float32)
    per_tok = tf.nn.sparse_softmax_cross_entropy_with_logits(
        labels=tf.cast(target_ids, tf.int32), logits=logits
    )
    w = tf.cast(mask, tf.float32)
    return tf.reduce_sum(per_tok * w, axis=1) / tf.maximum(tf.reduce_sum(w, axis=1), 1.0)


def tf_green_scores(token_ids: tf.Tensor, key: int, d: int = 4,
                    gamma: float = 0.5) -> tuple[tf.Tensor, tf.Tensor]:
    """TensorFlow equivalent of canarymark.green.green_scores."""
    ids = tf.reshape(tf.cast(token_ids, tf.uint64), [-1])
    positions = tf.range(tf.shape(ids)[0], dtype=tf.int64)
    w = tf.constant(depth_weights(d), dtype=tf.float64)
    weights = tf.stack([w], axis=0)  # (1, d)
    rounds = [tf.cast(tf_green_bit(key, j, positions, ids, gamma), tf.float64)
              for j in range(d)]
    g = tf.stack(rounds, axis=1)     # (T, d)
    gbar = tf.reduce_sum(g * weights, axis=1) / tf.cast(d, tf.float64)
    d_eff = (d * d) / tf.reduce_sum(tf.square(w))
    var = gamma * (1 - gamma) / (d_eff * tf.cast(tf.shape(gbar)[0], tf.float64))
    z = (tf.reduce_mean(gbar) - gamma) / tf.sqrt(var)
    return gbar, z


def tf_rank_pvalue(scores: Sequence[float], published_index: int,
                   higher_is_better: bool = True) -> tf.Tensor:
    """TensorFlow equivalent of canarymark.stats.rank_test's p-value."""
    s = tf.convert_to_tensor(scores, dtype=tf.float64)
    obs = s[published_index]
    extreme = s >= obs if higher_is_better else s <= obs
    return tf.cast(tf.reduce_sum(tf.cast(extreme, tf.int32)), tf.float64) / tf.cast(tf.shape(s)[0], tf.float64)


class TFLogitsBackend:
    """Score arbitrary text with a TF model (or any callable logits_fn)."""

    def __init__(self, logits_fn: Callable[[np.ndarray], np.ndarray],
                 tokenize_fn: Callable[[Sequence[str]], tuple[np.ndarray, np.ndarray, np.ndarray]]):
        """logits_fn(input_ids) -> logits[:, :-1, :]; tokenize_fn(texts) -> (ids, targets, mask)."""
        self._logits_fn = logits_fn
        self._tokenize_fn = tokenize_fn

    def mean_nll(self, texts: Sequence[str]) -> list[float]:
        ids, targets, mask = self._tokenize_fn(texts)
        logits = tf.convert_to_tensor(self._logits_fn(ids), dtype=tf.float32)
        nll = tf_mean_nll_from_logits(logits, targets, mask)
        return nll.numpy().astype(float).tolist()
