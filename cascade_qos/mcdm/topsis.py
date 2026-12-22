"""TOPSIS on pre-normalized [0, 1] benefit-oriented candidate pools."""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from cascade_qos.mcdm.weighted_sum import _validate_pool, _weights_to_array
from cascade_qos.types import CandidatePool


def topsis(pool: CandidatePool, weights: Mapping[str, float]) -> pd.Series:
    """Compute TOPSIS closeness coefficients in [0, 1] (higher is better)."""
    if len(pool.df) == 0:
        _validate_pool(pool)
        return pd.Series([], dtype=float, name="topsis_closeness")

    sub = _validate_pool(pool)
    w = _weights_to_array(weights, pool.attribute_cols)
    X = sub.to_numpy(dtype=float)
    V = X * w

    if len(pool.df) == 1:
        return pd.Series([1.0], index=pool.df.index, name="topsis_closeness")

    a_plus = V.max(axis=0)
    a_minus = V.min(axis=0)
    d_plus = np.sqrt(((V - a_plus) ** 2).sum(axis=1))
    d_minus = np.sqrt(((V - a_minus) ** 2).sum(axis=1))
    denom = d_plus + d_minus
    closeness = np.where(denom > 1e-12, d_minus / np.where(denom > 1e-12, denom, 1.0), 1.0)
    return pd.Series(closeness, index=pool.df.index, name="topsis_closeness")


def rank_topsis(pool: CandidatePool, weights: Mapping[str, float]) -> pd.DataFrame:
    """Return pool.df sorted best-first with a score column."""
    scores = topsis(pool, weights)
    out = pool.df.copy()
    out["score"] = scores
    return out.sort_values("score", ascending=False)
