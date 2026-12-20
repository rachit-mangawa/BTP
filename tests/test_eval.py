from __future__ import annotations

import pandas as pd
import pytest

from cascade_qos.data.tasks import TASK_LOOKUP_TABLE
from cascade_qos.eval.drift import simulate_drift_sequence
from cascade_qos.eval.metrics import (
    adaptation_lag,
    cost_quality_curve,
    cumulative_drift_regret,
    escalation_rate,
    fallback_trigger_rate,
    latency_percentiles_by_pass,
    mean_confidence_interval,
    random_router_baseline,
    regret,
    silent_mistake_rate,
    stability,
    summarize_decision_cost,
    tier_traffic_split,
    top1_hit_rate,
)
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


def test_metrics_edge_cases(synthetic_qws_normalized):
    pool_df = synthetic_qws_normalized.iloc[:15].copy()
    ref_w = TASK_LOOKUP_TABLE["streaming"]
    opt_scores = topsis(CandidatePool(pool_df, QWS_ATTRIBUTE_COLUMNS), ref_w)
    r_val = regret(pool_df, opt_scores, ref_w, QWS_ATTRIBUTE_COLUMNS)
    assert r_val >= 0.0

    # Adaptation lag: periodic vs every-round vs censored
    target = pool_df.index[0]
    pool_df.loc[target, "throughput"] = 0.9
    seq = simulate_drift_sequence(pool_df, QWS_ATTRIBUTE_COLUMNS, target, ["throughput"], n_rounds=10, degrade_start_round=4, profile="sudden", magnitude=0.9)
    res_every = adaptation_lag(seq.pools, target, 4, lambda p: "other" if p.loc[target, "throughput"] < 0.5 else target, reevaluation_period=None)
    assert res_every.lag_rounds == 0 and not res_every.censored
    res_periodic = adaptation_lag(seq.pools, target, 4, lambda p: "other" if p.loc[target, "throughput"] < 0.5 else target, reevaluation_period=3)
    assert res_periodic.lag_rounds == 2  # checkpoint at round 6
    res_censored = adaptation_lag(seq.pools, target, 4, lambda p: target, reevaluation_period=None)
    assert res_censored.censored and res_censored.lag_rounds is None

    assert stability([]) == 0.0
    assert stability(["A", "A", "A"]) == 0.0
    assert stability(["A", "B", "C"]) == pytest.approx(2 / 3)
    assert fallback_trigger_rate([True, False, True, False]) == pytest.approx(0.5)
    assert mean_confidence_interval([]).n == 0
    assert mean_confidence_interval([0.5]).mean == pytest.approx(0.5)
    assert summarize_decision_cost([0.1, 0.3], [1, 0]).mean_api_calls == pytest.approx(0.5)
    assert top1_hit_rate([0.0, 0.1, 0.0]) == pytest.approx(2 / 3)
    assert cumulative_drift_regret([0.5, 0.5, 0.1, 0.2], start_round=2) == pytest.approx(0.3)
    assert cumulative_drift_regret([0.5], start_round=5) == 0.0
    assert tier_traffic_split(["index", "laya", "llm", "index"])["index"] == pytest.approx(50.0)
    assert escalation_rate(["index", "llm"], ["cold", "warm"]) == {"cold": 0.0, "warm": 1.0}
    assert silent_mistake_rate(["laya", "laya", "llm"], [0.01, 0.10, 0.50], regret_threshold=0.05) == pytest.approx(0.5)
    lat = latency_percentiles_by_pass([0.1, 0.2, 0.01], ["cold", "cold", "warm"])
    assert lat["warm"][0] == pytest.approx(0.01)
    assert cost_quality_curve([0.4, 0.8], [0.2, 0.0], [0.0, 0.0], [0.5])[0][1] == pytest.approx(0.5)
    assert len(random_router_baseline([0.2, 0.0], [0.0, 0.0], [0.5], n_trials=20, seed=1)) == 1


def test_expected_calibration_error_and_brier_score():
    from cascade_qos.eval.metrics import binary_expected_calibration_error, brier_score

    assert binary_expected_calibration_error([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert brier_score([0.0, 1.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert binary_expected_calibration_error([0.8, 0.8], [0.0, 1.0]) == pytest.approx(0.3)
    assert brier_score([0.8, 0.8], [0.0, 1.0]) == pytest.approx(0.34)


def test_mcdm_oracle_uses_common_utility_scale(synthetic_qws_normalized):
    from cascade_qos.eval.metrics import best_per_pool_oracle_utility

    sample_cols = QWS_ATTRIBUTE_COLUMNS
    sample_pool = CandidatePool(synthetic_qws_normalized.iloc[:15].copy(), sample_cols)
    sample_weights = TASK_LOOKUP_TABLE["streaming"]
    u = best_per_pool_oracle_utility(sample_pool, sample_weights, sample_cols)
    assert 0.0 <= u <= 1.0

    # Verify common weighted-sum utility scale (not raw TOPSIS closeness=1.0)
    crafted_df = pd.DataFrame(
        {"a": [0.6, 0.2], "b": [0.6, 0.2]},
        index=["s0", "s1"],
    )
    crafted_pool = CandidatePool(crafted_df, ["a", "b"])
    u_crafted = best_per_pool_oracle_utility(crafted_pool, {"a": 0.5, "b": 0.5}, ["a", "b"])
    assert u_crafted == pytest.approx(0.6)


def test_pareto_hypervolume_uses_locked_nadir():
    import numpy as np
    from cascade_qos.eval.metrics import pareto_hypervolume

    nadir = (0.10, 0.30, 1000.0)  # locked (regret, cost_per_1k, p95_ms)
    hv1 = pareto_hypervolume(np.array([[0.01, 0.05, 50.0]]), nadir)
    hv2 = pareto_hypervolume(np.array([[0.01, 0.05, 50.0], [0.09, 0.25, 900.0]]), nadir)
    assert hv2 >= hv1 > 0.0
    # Adding a dominated point must not change hypervolume
    hv3 = pareto_hypervolume(np.array([[0.01, 0.05, 50.0], [0.05, 0.20, 500.0]]), nadir)
    assert hv3 == pytest.approx(hv1)
    # Point outside nadir contributes zero
    assert pareto_hypervolume(np.array([[0.20, 0.05, 50.0]]), nadir) == 0.0
    assert pareto_hypervolume(np.empty((0, 3)), nadir) == 0.0


def test_holm_bonferroni_monotonic():
    from cascade_qos.eval.metrics import holm_bonferroni

    adj = holm_bonferroni([0.001, 0.04, 0.03])
    assert adj[0] <= adj[2] <= adj[1]
    assert all(0.0 <= p <= 1.0 for p in adj)
    assert holm_bonferroni([]) == []


def test_compute_regret_vector_and_composite_profiles():
    from cascade_qos.eval.metrics import composite_regret_profiles, compute_regret_vector

    vec = compute_regret_vector(
        quality_regret=0.05,
        cost_usd_per_1k=0.15,
        oracle_cost_usd_per_1k=0.05,
        latency_ms=250.0,
        sla_latency_ms=200.0,
        escalation_regret=0.02,
        cache_poison_regret=0.01,
        drift_regret=0.03,
        instability_regret=0.04,
        mcdm_operator_regret=0.01,
    )
    expected_keys = {
        "selection_quality_regret",
        "cost_regret",
        "latency_sla_regret",
        "routing_escalation_regret",
        "cache_poisoning_regret",
        "drift_regret",
        "instability_missingness_regret",
        "mcdm_operator_regret",
    }
    assert set(vec.keys()) == expected_keys
    assert vec["selection_quality_regret"] == pytest.approx(0.05)
    assert vec["cost_regret"] == pytest.approx(0.10)
    assert vec["latency_sla_regret"] == pytest.approx(0.25)

    profiles = composite_regret_profiles(vec)
    assert set(profiles.keys()) == {"cost_first", "latency_critical", "accuracy_first"}
    assert all(0.0 <= v <= 1.0 for v in profiles.values())

    zero_vec = compute_regret_vector(0.0, 0.05, 0.10, 50.0, 200.0)
    assert all(v == 0.0 for v in zero_vec.values())
    assert all(v == 0.0 for v in composite_regret_profiles(zero_vec).values())


def test_cliffs_delta_and_paired_median_ci():
    from cascade_qos.eval.metrics import cliffs_delta, paired_median_diff_ci

    assert cliffs_delta([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)
    assert cliffs_delta([10.0, 11.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert cliffs_delta([1.0, 2.0], [10.0, 11.0]) == pytest.approx(-1.0)
    assert cliffs_delta([], [1.0]) == 0.0

    ci = paired_median_diff_ci([0.1, 0.2, 0.3, 0.4], [0.2, 0.3, 0.4, 0.5], n_resamples=200, seed=42)
    assert ci.median == pytest.approx(-0.1)
    assert ci.lower <= ci.median <= ci.upper
    assert ci.n == 4


def test_token_latency_summary_and_pricing():
    from cascade_qos.eval.metrics import PRICING_TABLE_DATED, summarize_token_latency_cost

    assert "2026-12" in PRICING_TABLE_DATED
    summary = summarize_token_latency_cost(
        prompt_tokens=[0, 1000, 0, 2000],
        completion_tokens=[0, 200, 0, 400],
        tiers=["index", "llm", "laya", "llm"],
        latencies_ms=[2.0, 450.0, 15.0, 550.0],
    )
    assert summary["prompt_tokens_total"] == 3000
    assert summary["completion_tokens_total"] == 600
    assert summary["tier2_escalation_pct"] == pytest.approx(50.0)
    assert summary["latency_p95_ms"] >= summary["latency_p50_ms"]
    assert summary["latency_p99_ms"] >= summary["latency_p95_ms"]
    assert summary["cost_usd_per_1k"] > 0.0


def test_build_no_query_untouched_table_and_export(tmp_path):
    from cascade_qos.analysis.stage_figures import export_no_query_untouched_table
    from cascade_qos.eval.metrics import build_no_query_untouched_table

    regimes = {
        "stable": pd.DataFrame(
            {
                "valid_weights": [True, True, True, True],
                "fallback_triggered": [False, False, True, False],
                "regret": [0.01, 0.02, 0.05, 0.00],
                "latency_ms": [2.0, 12.0, 15.0, 400.0],
            }
        ),
        "drift": pd.DataFrame(
            {
                "weights_json": ['{"a": 0.5, "b": 0.5}', "invalid-json"],
                "fallback_triggered": [False, True],
                "regret": [0.02, 0.08],
                "latency_seconds": [0.01, 0.50],
            }
        ),
    }
    tbl = build_no_query_untouched_table(regimes)
    assert len(tbl) == 2
    assert list(tbl["regime"]) == ["stable", "drift"]
    assert tbl.loc[tbl["regime"] == "stable", "valid_weight_vectors_pct"].iloc[0] == pytest.approx(100.0)
    assert tbl.loc[tbl["regime"] == "stable", "deterministic_fallback_pct"].iloc[0] == pytest.approx(25.0)
    assert tbl.loc[tbl["regime"] == "stable", "max_single_query_regret"].iloc[0] == pytest.approx(0.05)
    assert tbl.loc[tbl["regime"] == "drift", "valid_weight_vectors_pct"].iloc[0] == pytest.approx(50.0)
    assert tbl.loc[tbl["regime"] == "drift", "p99_latency_ms"].iloc[0] > 400.0

    written = export_no_query_untouched_table(regimes, tmp_path)
    assert any(p.name == "table4_no_query_untouched.tex" and p.exists() for p in written)
    assert (tmp_path / "table4_no_query_untouched.csv").exists()

    # Missing telemetry columns must yield NaN rather than silently reporting 100% compliance / 0 regret
    import math
    missing_tbl = build_no_query_untouched_table({"missing_cols": pd.DataFrame({"task_key": ["t1", "t2"]})})
    row = missing_tbl.iloc[0]
    assert row["n_queries"] == 2
    assert math.isnan(row["valid_weight_vectors_pct"])
    assert math.isnan(row["deterministic_fallback_pct"])
    assert math.isnan(row["max_single_query_regret"])
    assert math.isnan(row["p99_latency_ms"])


def test_crc_raw_scores_alpha_005_feasible():
    from cascade_qos.eval.metrics import crc_threshold_raw

    # 50 calibration families with 1 error -> (1 + 1) / 51 = 0.0392 <= 0.05
    tau = crc_threshold_raw(confs=[0.5] * 5 + [0.8] * 45, losses=[1.0] + [0.0] * 49, alpha=0.05)
    assert tau < 1.0
    assert tau == pytest.approx(0.5)


def test_crc_threshold_raw_edge_cases():
    from cascade_qos.eval.metrics import crc_threshold_raw

    # Low-conf items have errors, high-conf items are clean -> selects 0.8
    tau = crc_threshold_raw(confs=[0.5] * 5 + [0.8] * 45, losses=[1.0] * 5 + [0.0] * 45, alpha=0.05)
    assert tau == pytest.approx(0.8)

    # Infeasible when n=10 at alpha=0.05 (1/11 = 0.0909 > 0.05) -> returns 1.0
    assert crc_threshold_raw(confs=[0.9] * 10, losses=[0.0] * 10, alpha=0.05) == pytest.approx(1.0)

    # Empty -> 1.0
    assert crc_threshold_raw(confs=[], losses=[], alpha=0.05) == pytest.approx(1.0)

    # Mismatched lengths -> ValueError
    with pytest.raises(ValueError):
        crc_threshold_raw(confs=[0.5, 0.8], losses=[0.0], alpha=0.05)
