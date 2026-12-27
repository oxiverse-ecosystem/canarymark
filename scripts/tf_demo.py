"""TensorFlow / Keras demo of the CanaryMark scoring kernels.

Note: transformers>=5 removed TF* model classes; use transformers<5 for
TFGPT2LMHeadModel, or plug any Keras causal LM into TFLogitsBackend.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from canarymark.backends.tf_backend import (
    TFLogitsBackend,
    tf_green_scores,
    tf_mean_nll_from_logits,
    tf_rank_pvalue,
)
from canarymark.green import green_scores


def main():
    tf.random.set_seed(0)
    rng = np.random.default_rng(0)

    # Minimal trainable Keras causal LM: demonstrates logits -> NLL with TF ops.
    vocab, seq, dim = 256, 32, 32
    x = tf.keras.Input(shape=(seq,), dtype=tf.int32)
    h = tf.keras.layers.Embedding(vocab, dim)(x)
    h = tf.keras.layers.LayerNormalization()(h)
    logits = tf.keras.layers.Dense(vocab)(h)
    keras_lm = tf.keras.Model(x, logits)

    def tokenize_fn(texts):
        ids = np.array([rng.integers(0, vocab, size=seq) for _ in texts], dtype=np.int32)
        targets = ids[:, 1:].astype(np.int32)
        mask = np.ones_like(targets, dtype=np.float32)
        return ids, targets, mask

    def logits_fn(ids):
        return keras_lm(ids, training=False).numpy()[:, :-1, :]

    def nll_from_ids(ids):
        logits = keras_lm(ids, training=False)[:, :-1, :]
        labels = ids[:, 1:]
        mask = tf.ones_like(labels, dtype=tf.float32)
        return tf_mean_nll_from_logits(logits, labels, mask).numpy()

    # 1. Gray-box canary loss comparison (published vs counterfactuals)
    ids = rng.integers(0, vocab, size=(8, seq), dtype=np.int32)
    nll = nll_from_ids(ids)
    print(f"TF Keras LM mean NLL per sequence: {np.round(nll, 3)}")

    backend = TFLogitsBackend(logits_fn=lambda ids: keras_lm(ids, training=False)[:, :-1, :],
                              tokenize_fn=tokenize_fn)
    print(f"NLL on synthetic texts: {np.round(backend.mean_nll(['a', 'b']), 3)}")

    # 2. Green-list radioactivity detector + NumPy parity
    token_ids = rng.integers(0, vocab, size=500)
    g_tf, z_tf = tf_green_scores(tf.constant(token_ids), key=1234, d=4)
    g_np, z_np = green_scores(token_ids, key=1234, d=4)
    print(f"green z (TF)={float(z_tf):.4f}, z (NumPy)={z_np:.4f}, "
          f"max|gbar diff|={float(tf.reduce_max(tf.abs(g_tf - g_np))):.2e}")

    # 3. Rank p-value
    print(f"rank p-value (published rank 1 of 20): "
          f"{float(tf_rank_pvalue([0.9] + [0.1]*19, 0)):.3f}")


if __name__ == "__main__":
    main()
