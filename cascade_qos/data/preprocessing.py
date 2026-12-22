"""Normalization, imputation, missingness injection, and pool sampling."""
from __future__ import annotations

import warnings
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from cascade_qos.types import COST_ATTRIBUTES, QWS_ATTRIBUTE_COLUMNS


def normalize_benefit_oriented(
    df: pd.DataFrame,
    attribute_cols: Sequence[str] = QWS_ATTRIBUTE_COLUMNS,
    cost_attributes: Iterable[str] = COST_ATTRIBUTES,
) -> pd.DataFrame:
    """Min-max normalize attribute_cols to [0, 1] and invert cost attributes."""
    cost_set = set(cost_attributes)
    out = df.copy()
    degenerate_cols = []
    for col in attribute_cols:
        if col not in out.columns:
            raise KeyError(f"attribute column '{col}' not found in df.columns={list(out.columns)}")
        col_min = out[col].min(skipna=True)
        col_max = out[col].max(skipna=True)
        rng = col_max - col_min
        if pd.isna(rng) or rng <= 1e-12:
            degenerate_cols.append(col)
            normalized = pd.Series(0.5, index=out.index).where(out[col].notna(), other=np.nan)
        else:
            normalized = (out[col] - col_min) / rng
        if col in cost_set:
            normalized = 1.0 - normalized
        out[col] = normalized
    if degenerate_cols:
        warnings.warn(
            f"normalize_benefit_oriented: zero-variance columns set to 0.5: {degenerate_cols}",
            stacklevel=2,
        )
    return out


def impute_missing(
    df: pd.DataFrame,
    attribute_cols: Sequence[str] = QWS_ATTRIBUTE_COLUMNS,
    strategy: str = "column_mean",
) -> pd.DataFrame:
    """Fill missing QoS values using column_mean, column_median, or neutral (0.5)."""
    out = df.copy()
    for col in attribute_cols:
        if out[col].isnull().any():
            if strategy == "column_mean":
                fill_val = out[col].mean(skipna=True)
            elif strategy == "column_median":
                fill_val = out[col].median(skipna=True)
            elif strategy == "neutral":
                fill_val = 0.5
            else:
                raise ValueError(f"unknown imputation strategy: {strategy}")
            out[col] = out[col].fillna(fill_val)
    return out


def sample_candidate_pool(
    df: pd.DataFrame,
    n: int,
    seed: int,
    replace: bool = False,
) -> pd.DataFrame:
    """Draw a reproducible random subset of n rows."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not replace and n > len(df):
        raise ValueError(f"Cannot sample n={n} without replacement from {len(df)} rows.")
    return df.sample(n=n, random_state=seed, replace=replace).copy()


def inject_missingness(
    df: pd.DataFrame,
    attribute_cols: Sequence[str],
    fraction: float,
    seed: int,
) -> pd.DataFrame:
    """Randomly mask a fraction of (row, attribute) cells to NaN."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    rng = np.random.default_rng(seed)
    out = df.copy()
    mask = rng.random((len(out), len(attribute_cols))) < fraction
    for j, col in enumerate(attribute_cols):
        out.loc[mask[:, j], col] = np.nan
    return out
