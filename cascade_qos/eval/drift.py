"""Controlled QoS drift simulation with 3 profiles and shared drift alert hook."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from cascade_qos.types import CandidatePool


def find_common_top_choice(
    pool: CandidatePool,
    methods: Dict[str, Callable[[CandidatePool], pd.Series]],
) -> Optional[object]:
    """Find a service_id that is #1 under every method in methods."""
    top_choices = set()
    for fn in methods.values():
        top_choices.add(fn(pool).sort_values(ascending=False).index[0])
    return next(iter(top_choices)) if len(top_choices) == 1 else None


def _degradation_curve(
    profile: str,
    n_rounds: int,
    degrade_start_round: int,
    magnitude: float,
) -> np.ndarray:
    curve = np.ones(n_rounds)
    if profile == "sudden":
        curve[degrade_start_round:] = 1.0 - magnitude
    elif profile == "gradual":
        remaining = n_rounds - degrade_start_round
        curve[degrade_start_round:] = 1.0 - np.linspace(0.0, magnitude, num=remaining)
    elif profile == "sudden_then_recover":
        recover_round = degrade_start_round + max(1, (n_rounds - degrade_start_round) // 2)
        curve[degrade_start_round:recover_round] = 1.0 - magnitude
        curve[recover_round:] = 1.0
    else:
        raise ValueError(f"unknown degradation profile: {profile!r}")
    return curve


@dataclass
class DriftSequence:
    pools: List[pd.DataFrame]
    target_service_id: object
    degraded_attributes: List[str]
    degrade_start_round: int
    profile: str
    magnitude: float
    seed: int


def simulate_drift_sequence(
    pool: pd.DataFrame,
    attribute_cols: Sequence[str],
    target_service_id: object,
    degraded_attributes: Sequence[str],
    n_rounds: int = 20,
    degrade_start_round: int = 8,
    profile: str = "sudden",
    magnitude: float = 0.7,
    seed: int = 0,
) -> DriftSequence:
    """Produce n_rounds snapshots where target_service_id degrades starting at degrade_start_round."""
    if target_service_id not in pool.index:
        raise KeyError(f"target_service_id {target_service_id!r} not found in pool index")
    for a in degraded_attributes:
        if a not in attribute_cols:
            raise ValueError(f"degraded attribute '{a}' not in attribute_cols")
    if not 0 < degrade_start_round < n_rounds:
        raise ValueError("degrade_start_round must be strictly between 0 and n_rounds")

    curve = _degradation_curve(profile, n_rounds, degrade_start_round, magnitude)
    original_values = {a: pool.loc[target_service_id, a] for a in degraded_attributes}

    pools = []
    for round_idx in range(n_rounds):
        snapshot = pool.copy()
        factor = curve[round_idx]
        for a in degraded_attributes:
            snapshot.loc[target_service_id, a] = original_values[a] * factor
        pools.append(snapshot)

    return DriftSequence(
        pools=pools,
        target_service_id=target_service_id,
        degraded_attributes=list(degraded_attributes),
        degrade_start_round=degrade_start_round,
        profile=profile,
        magnitude=magnitude,
        seed=seed,
    )


def make_drift_alert_fn(
    attribute_cols: Sequence[str],
    drop_threshold: float = 0.15,
) -> Callable[[pd.DataFrame, int], bool]:
    """Return a stateful (pool, round_idx) -> bool hook that alerts when any service's mean QoS drops."""
    prev_means: List[Optional[pd.Series]] = [None]

    def _alert(pool: pd.DataFrame, round_idx: int) -> bool:
        curr = pool.loc[:, list(attribute_cols)].mean(axis=1)
        prev = prev_means[0]
        prev_means[0] = curr
        if prev is None or round_idx == 0:
            return False
        common = curr.index.intersection(prev.index)
        if len(common) == 0:
            return False
        max_drop = float((prev.loc[common] - curr.loc[common]).max())
        return max_drop >= drop_threshold

    return _alert


def wsdream2_to_drift_sequence(
    long_df: pd.DataFrame,
    service_ids: Sequence[int],
    value_col: str = "value",
) -> Dict[int, pd.DataFrame]:
    """Build per-user time-slice DataFrames from WS-DREAM Dataset #2 long format."""
    sub = long_df[long_df["service_id"].isin(service_ids)]
    out: Dict[int, pd.DataFrame] = {}
    for user_id, group in sub.groupby("user_id"):
        out[user_id] = group.pivot(index="time_slice", columns="service_id", values=value_col).sort_index()
    return out
