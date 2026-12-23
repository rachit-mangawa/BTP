from __future__ import annotations

import json

import pandas as pd
import pytest

from scripts.eval.drift import find_common_top_choice, make_drift_alert_fn, simulate_drift_sequence
from scripts.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


def test_drift_sequence_and_consensus(synthetic_qws_normalized):
    pool_df = synthetic_qws_normalized.iloc[:15].copy()
    pool = CandidatePool(pool_df, QWS_ATTRIBUTE_COLUMNS)
    target = pool_df.index[0]
    pool_df.loc[target, "throughput"] = 0.9

    assert find_common_top_choice(pool, {"a": lambda p: pd.Series(range(len(p)), index=p.index), "b": lambda p: pd.Series(range(len(p)), index=p.index)}) == pool_df.index[-1]
    assert find_common_top_choice(pool, {"a": lambda p: pd.Series(range(len(p)), index=p.index), "b": lambda p: pd.Series(reversed(range(len(p))), index=p.index)}) is None

    seq_sudden = simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, target, ["throughput"], n_rounds=10, degrade_start_round=4, profile="sudden", magnitude=0.8)
    assert seq_sudden.pools[3].loc[target, "throughput"] == pytest.approx(pool_df.loc[target, "throughput"])
    assert seq_sudden.pools[4].loc[target, "throughput"] == pytest.approx(pool_df.loc[target, "throughput"] * 0.2)

    seq_grad = simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, target, ["throughput"], n_rounds=10, degrade_start_round=4, profile="gradual", magnitude=0.8)
    grad_vals = [p.loc[target, "throughput"] for p in seq_grad.pools[4:]]
    assert all(grad_vals[i] >= grad_vals[i + 1] for i in range(len(grad_vals) - 1))

    seq_rec = simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, target, ["throughput"], n_rounds=10, degrade_start_round=4, profile="sudden_then_recover", magnitude=0.8)
    assert seq_rec.pools[-1].loc[target, "throughput"] == pytest.approx(pool_df.loc[target, "throughput"])

    with pytest.raises(KeyError):
        simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, "missing_svc", ["throughput"])
    with pytest.raises(ValueError):
        simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, target, ["missing_attr"])
    with pytest.raises(ValueError):
        simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, target, ["throughput"], n_rounds=10, degrade_start_round=0)

    alert = make_drift_alert_fn(QWS_ATTRIBUTE_COLUMNS, drop_threshold=0.05)
    assert alert(seq_sudden.pools[0], 0) is False
    assert alert(seq_sudden.pools[4], 4) is True

