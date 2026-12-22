"""Weighted-sum multi-criteria scoring on pre-normalized [0, 1] pools."""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from cascade_qos.types import CandidatePool


def _weights_to_array(weights: Mapping[str, float], attribute_cols: Sequence[str]) -> np.ndarray:
    missing = [c for c in attribute_cols if c not in weights]
    if missing:
        raise ValueError(f"weights is missing entries for attribute columns: {missing}")
    w = np.array([float(weights[c]) for c in attribute_cols], dtype=float)
    if np.any(w < -1e-9):
        raise ValueError(f"weights must be non-negative, got {dict(zip(attribute_cols, w))}")
    total = w.sum()
    if total <= 0:
        raise ValueError("weights must sum to a positive number")
    if not np.isclose(total, 1.0, atol=1e-3):
        w = w / total
    return w


def _validate_pool(pool: CandidatePool) -> pd.DataFrame:
    if len(pool.attribute_cols) == 0:
        raise ValueError("attribute_cols must be non-empty")
    for c in pool.attribute_cols:
        if c not in pool.df.columns:
            raise KeyError(f"attribute column '{c}' not found in df.columns={list(pool.df.columns)}")
    sub = pool.df.loc[:, list(pool.attribute_cols)]
    if sub.isnull().any().any():
        bad_cols = sub.columns[sub.isnull().any()].tolist()
        raise ValueError(f"received NaN values in columns {bad_cols}; impute before scoring.")
    return sub


def weighted_sum(pool: CandidatePool, weights: Mapping[str, float]) -> pd.Series:
    """Score every row of pool as a weighted sum of attribute_cols."""
    sub = _validate_pool(pool)
    w = _weights_to_array(weights, pool.attribute_cols)
    scores = sub.to_numpy(dtype=float) @ w
    return pd.Series(scores, index=pool.df.index, name="weighted_sum_score")


def rank_weighted_sum(pool: CandidatePool, weights: Mapping[str, float]) -> pd.DataFrame:
    """Return pool.df sorted best-first with a score column."""
    scores = weighted_sum(pool, weights)
    out = pool.df.copy()
    out["score"] = scores
    return out.sort_values("score", ascending=False)
