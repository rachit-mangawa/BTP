"""Deterministic MCDM scoring strategies (Step 4)."""
from __future__ import annotations

from cascade_qos.mcdm.dispatch import ACTION_DISPATCH, score_pool
from cascade_qos.mcdm.skyline import skyline, skyline_then_topsis
from cascade_qos.mcdm.topsis import rank_topsis, topsis
from cascade_qos.mcdm.weighted_sum import rank_weighted_sum, weighted_sum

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
