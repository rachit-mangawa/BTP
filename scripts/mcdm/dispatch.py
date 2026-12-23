"""Deterministic MCDM action dispatch and scoring (Step 4)."""
from __future__ import annotations

from typing import Callable, Dict

import pandas as pd

from scripts.mcdm.skyline import skyline_then_topsis
from scripts.mcdm.topsis import topsis
from scripts.mcdm.weighted_sum import weighted_sum
from scripts.types import CandidatePool

ACTION_DISPATCH: Dict[str, Callable[[CandidatePool, dict], pd.Series]] = {
    "weighted_sum": weighted_sum,
    "topsis": topsis,
    "skyline_then_topsis": skyline_then_topsis,
}


def score_pool(pool: CandidatePool, weights: Dict[str, float], strategy: str) -> pd.Series:
    """Score a candidate pool using the named MCDM strategy, preserving full pool index."""
    action_fn = ACTION_DISPATCH.get(strategy)
    if action_fn is None:
        raise ValueError(f"strategy '{strategy}' is not in ACTION_DISPATCH {list(ACTION_DISPATCH)}")
    ranking = action_fn(pool, weights)
    if len(ranking) < len(pool.index):
        padded = pd.Series(0.0, index=pool.index)
        padded.update(ranking)
        return padded
    return ranking
