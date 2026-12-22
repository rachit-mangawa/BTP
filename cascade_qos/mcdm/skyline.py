"""Numba-accelerated Skyline (Pareto-optimal) filtering and skyline_then_topsis."""
from __future__ import annotations

from typing import Mapping

import numba
import numpy as np
import pandas as pd

from cascade_qos.mcdm.topsis import topsis
from cascade_qos.mcdm.weighted_sum import _validate_pool
from cascade_qos.types import CandidatePool


@numba.njit(fastmath=True)
def _skyline_numba(X: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    m = X.shape[1]
    dominated = np.zeros(n, dtype=numba.boolean)
    for i in range(n):
        if dominated[i]:
            continue
        for j in range(i + 1, n):
            if dominated[j]:
                continue
            i_ge_j = True
            j_ge_i = True
            for k in range(m):
                if X[i, k] < X[j, k]:
                    i_ge_j = False
                elif X[i, k] > X[j, k]:
                    j_ge_i = False
                if not i_ge_j and not j_ge_i:
                    break
            if i_ge_j and not j_ge_i:
                dominated[j] = True
            elif j_ge_i and not i_ge_j:
                dominated[i] = True
    return dominated


def skyline(pool: CandidatePool, chunk_size: int = 500) -> pd.Index:
    """Return the index labels of non-dominated (Pareto-optimal) rows."""
    _ = chunk_size
    sub = _validate_pool(pool)
    n = len(pool.df)
    if n == 0:
        return pool.df.index[:0]
    if n == 1:
        return pool.df.index
    dominated = _skyline_numba(sub.to_numpy(dtype=float))
    return pool.df.index[~dominated]


def skyline_then_topsis(
    pool: CandidatePool,
    weights: Mapping[str, float],
    chunk_size: int = 500,
) -> pd.Series:
    """Filter to the skyline set, then rank with TOPSIS; non-skyline rows get -1.0."""
    sky_idx = skyline(pool, chunk_size=chunk_size)
    sky_pool = CandidatePool(pool.df.loc[sky_idx], pool.attribute_cols)
    sky_scores = topsis(sky_pool, weights)
    out = pd.Series(-1.0, index=pool.df.index, dtype=float, name="skyline_topsis_score")
    out.loc[sky_idx] = sky_scores
    return out
