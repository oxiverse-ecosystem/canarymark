"""CanaryMark: provable watermarking for detecting unauthorized LLM training."""

from .embed import Manifest, embed_directory
from .key import COMPACT_ALPHABET, INVISIBLE_ALPHABET, KeyedRNG, new_secret
from .stats import RankResult, combined_bonferroni, loss_z_test, rank_test

__version__ = "0.1.0"
__all__ = [
    "Manifest", "embed_directory", "KeyedRNG", "INVISIBLE_ALPHABET", "COMPACT_ALPHABET",
    "new_secret", "rank_test", "RankResult", "loss_z_test", "combined_bonferroni",
]
