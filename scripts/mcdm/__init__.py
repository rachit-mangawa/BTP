"""Deterministic MCDM scoring strategies (Step 4)."""
from __future__ import annotations

from scripts.mcdm.dispatch import ACTION_DISPATCH, score_pool
from scripts.mcdm.skyline import skyline, skyline_then_topsis
from scripts.mcdm.topsis import rank_topsis, topsis
from scripts.mcdm.weighted_sum import rank_weighted_sum, weighted_sum

__all__ = [
    "weighted_sum",
    "rank_weighted_sum",
    "topsis",
    "rank_topsis",
    "skyline",
    "skyline_then_topsis",
    "ACTION_DISPATCH",
    "score_pool",
]
