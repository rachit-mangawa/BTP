from __future__ import annotations

import json

import pandas as pd
import pytest

from cascade_qos.analysis.figures import build_all_figures
from cascade_qos.analysis.tables import build_all_tables
from cascade_qos.data.tasks import TASK_LOOKUP_TABLE, TASK_PROFILES, HELD_OUT_TASKS
from cascade_qos.eval.drift import find_common_top_choice, make_drift_alert_fn, simulate_drift_sequence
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
from cascade_qos.eval.protocols import (
    DRIFT_KEY_COLUMNS,
    DRIFT_RESULT_FIELDS,
    STABLE_KEY_COLUMNS,
    STABLE_RESULT_FIELDS,
    run_drift_protocol,
    run_stability_protocol,
    run_stable_protocol,
)
from cascade_qos.eval.storage import CsvStorage
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.tiers.tier2_llm import AgentController, DirectWeightReasoner, MockBackend
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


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


def test_resumable_protocols_and_analysis(tmp_path, synthetic_qws_normalized):
    w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
    r1 = json.dumps({"weights": w, "strategy": "topsis", "justification": "ok1"})
    w2 = {c: (0.4 if i == 0 else 0.6 / (len(QWS_ATTRIBUTE_COLUMNS) - 1)) for i, c in enumerate(QWS_ATTRIBUTE_COLUMNS)}
    r2 = json.dumps({"weights": w2, "strategy": "weighted_sum", "justification": "ok2"})
    backend = MockBackend(responses=[r1, r2, r1, r2])
    agent = AgentController(backend, QWS_ATTRIBUTE_COLUMNS, tmp_path / "mem.jsonl", reasoning_strategy=DirectWeightReasoner())

    runs_dir = tmp_path / "runs"
    tables_dir = tmp_path / "tables"
    figs_dir = tmp_path / "figures"

    st_storage = CsvStorage(runs_dir / "stable_mock.csv", STABLE_KEY_COLUMNS, STABLE_RESULT_FIELDS)
    st_df = run_stable_protocol(
        synthetic_qws_normalized,
        QWS_ATTRIBUTE_COLUMNS,
        st_storage,
        agent,
        n_pools=2,
        pool_size=15,
        is_synthetic_data=True,
        task_profiles=TASK_PROFILES[:2],
        held_out_tasks=(),
        conditions=("global_fixed", "lookup_table"),
        n_passes=2,
    )
    assert len(st_df) == 16
    assert not st_storage.should_run({"task_key": TASK_PROFILES[0].key, "pool_seed": 1000, "condition": "global_fixed", "pass_idx": 0})
    st_df_resumed = run_stable_protocol(
        synthetic_qws_normalized,
        QWS_ATTRIBUTE_COLUMNS,
        st_storage,
        agent,
        n_pools=2,
        pool_size=15,
        is_synthetic_data=True,
        task_profiles=TASK_PROFILES[:2],
        held_out_tasks=(),
        conditions=("global_fixed", "lookup_table"),
        n_passes=2,
    )
    assert len(st_df_resumed) == 16

    dr_storage = CsvStorage(runs_dir / "drift_mock.csv", DRIFT_KEY_COLUMNS, DRIFT_RESULT_FIELDS)
    dr_df = run_drift_protocol(
        synthetic_qws_normalized,
        QWS_ATTRIBUTE_COLUMNS,
        dr_storage,
        agent,
        n_trials=1,
        pool_size=15,
        n_rounds=10,
        degrade_start_round=4,
        degradation_profile="sudden_then_recover",
        is_synthetic_data=True,
        task_profiles=TASK_PROFILES[:2],
        held_out_tasks=HELD_OUT_TASKS[:1],
        conditions=("global_fixed", "lookup_table"),
    )
    assert len(dr_df) >= 2

    stab = run_stability_protocol(
        agent,
        TASK_PROFILES[0].description,
        CandidatePool(synthetic_qws_normalized.iloc[:15], QWS_ATTRIBUTE_COLUMNS),
        n_repeats=2,
    )
    assert stab.weight_variance > 0.0

    with pytest.raises(RuntimeError):
        build_all_tables(runs_dir, tables_dir, allow_synthetic=False)
    tables = build_all_tables(runs_dir, tables_dir, allow_synthetic=True)
    assert "stable_summary" in tables and len(tables["stable_summary"]) == 1
    pd.DataFrame({
        "threshold": [0.0, 1.0],
        "escalation_rate": [0.0, 1.0],
        "cascade_mean_regret": [0.05, 0.01],
        "random_router_mean_regret": [0.05, 0.01],
        "silent_mistake_rate": [0.1, 0.0],
    }).to_csv(tables_dir / "cost_quality_curve.csv", index=False)
    figs = build_all_figures(runs_dir, tables_dir, figs_dir)
    assert len(figs) >= 2


def test_expanded_metrics_and_all_figures(tmp_path, synthetic_qws_normalized):
    import warnings
    from cascade_qos.eval.metrics import (
        attribute_failure_mode,
        aurc,
        bootstrap_ci,
        cost_save_at_matched_quality,
        dollar_cost_per_1k,
        expected_calibration_error,
        gap_at_oracle,
        ndcg_at_k,
        selected_service_qos,
        weight_cosine_similarity,
        weight_mae,
        wilcoxon_p_value,
        write_back_poison_rate,
    )
    from cascade_qos.eval.protocols import (
        run_missingness_protocol,
        run_online_stream_protocol,
        run_scalability_protocol,
        run_threshold_grid_protocol,
        run_wsdream2_drift_protocol,
    )
    from cascade_qos.tiers.cascade import CascadeController
    from cascade_qos.tiers.tier0_index import SemanticIndex
    from test_tiers import _FakeEmbedder, _FakeSystem1

    pool_df = synthetic_qws_normalized.iloc[:20].copy()
    pool = CandidatePool(pool_df, QWS_ATTRIBUTE_COLUMNS)
    ref_w = TASK_LOOKUP_TABLE["streaming"]
    from cascade_qos.mcdm.weighted_sum import weighted_sum
    scores = weighted_sum(pool, ref_w)

    assert ndcg_at_k(pool_df, scores, ref_w, QWS_ATTRIBUTE_COLUMNS, k=5) == pytest.approx(1.0, abs=1e-6)
    assert weight_cosine_similarity(ref_w, ref_w, QWS_ATTRIBUTE_COLUMNS) == pytest.approx(1.0, abs=1e-6)
    assert all(v == 0.0 for v in weight_mae(ref_w, ref_w, QWS_ATTRIBUTE_COLUMNS).values())
    assert len(selected_service_qos(pool_df, scores, QWS_ATTRIBUTE_COLUMNS)) == len(QWS_ATTRIBUTE_COLUMNS)
    assert dollar_cost_per_1k([1000], [200], ["llm"]) > 0.0

    ece, bins_df = expected_calibration_error([0.9, 0.2], [0.0, 0.2], regret_threshold=0.05)
    assert 0.0 <= ece <= 1.0 and len(bins_df) >= 1
    assert aurc([0.0, 0.5, 1.0], [0.2, 0.1, 0.0]) > 0.0
    assert cost_save_at_matched_quality([(0.5, 0.2, 0.01), (0.9, 1.0, 0.01)], 0.01) == pytest.approx(80.0)
    assert gap_at_oracle(0.03) == pytest.approx(0.03)
    assert write_back_poison_rate(["index", "index", "laya"], [0.0, 0.1, 0.2]) == pytest.approx(0.5)
    assert attribute_failure_mode("index", 0.1, ref_w, ref_w, "topsis", "topsis", QWS_ATTRIBUTE_COLUMNS) == "tier0_collision"
    assert attribute_failure_mode("laya", 0.1, ref_w, ref_w, "weighted_sum", "topsis", QWS_ATTRIBUTE_COLUMNS) == "strategy_mismatch"
    assert attribute_failure_mode("laya", 0.0, ref_w, ref_w, "topsis", "topsis", QWS_ATTRIBUTE_COLUMNS) == "none"

    bci = bootstrap_ci([0.1, 0.2, 0.3], n_resamples=100, seed=1)
    assert bci.lower <= bci.mean <= bci.upper
    assert 0.0 <= wilcoxon_p_value([0.1, 0.2, 0.3], [0.2, 0.3, 0.4]) <= 1.0

    w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
    backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "ok"}))
    agent = AgentController(backend, QWS_ATTRIBUTE_COLUMNS, tmp_path / "m.jsonl", reasoning_strategy=DirectWeightReasoner())
    cas = CascadeController(agent, SemanticIndex(tmp_path / "idx.db", _FakeEmbedder()), _FakeSystem1(confidence=0.8))

    sc_df = run_scalability_protocol(synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, cas, agent, pool_sizes=[10, 20], n_repeats=1)
    mi_df = run_missingness_protocol(synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, cas, agent, fractions=[0.0, 0.1], n_pools=1, pool_size=15)
    onl_df = run_online_stream_protocol(synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, cas, n_requests=10, rolling_window=5, pool_size=15)
    tg_df = run_threshold_grid_protocol(
        synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, agent,
        lambda: SemanticIndex(tmp_path / "tg.db", _FakeEmbedder()),
        _FakeSystem1(confidence=0.75),
        similarity_thresholds=[0.8, 0.9], confidence_thresholds=[0.6, 0.8], n_pools=1, pool_size=15,
    )
    runs_dir = tmp_path / "runs2"
    tables_dir = tmp_path / "tables2"
    figs_dir = tmp_path / "figs2"
    runs_dir.mkdir()
    tables_dir.mkdir()

    st_storage = CsvStorage(runs_dir / "stable_mock.csv", STABLE_KEY_COLUMNS, STABLE_RESULT_FIELDS)
    cas_stable = CascadeController(agent, SemanticIndex(tmp_path / "idx_stable.db", _FakeEmbedder()), _FakeSystem1(confidence=0.8))
    run_stable_protocol(
        synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, st_storage, agent,
        n_pools=1, pool_size=15, is_synthetic_data=True,
        task_profiles=TASK_PROFILES[:4], held_out_tasks=HELD_OUT_TASKS[:1],
        conditions=("global_fixed", "lookup_table", "agent_full", "cascade"),
        n_passes=2, cascade_controller=cas_stable, include_paraphrased_warm=True, paraphrases_per_task=1,
    )
    dr_storage = CsvStorage(runs_dir / "drift_mock.csv", DRIFT_KEY_COLUMNS, DRIFT_RESULT_FIELDS)
    run_drift_protocol(
        synthetic_qws_normalized, QWS_ATTRIBUTE_COLUMNS, dr_storage, agent,
        n_trials=1, pool_size=15, n_rounds=8, degrade_start_round=3,
        degradation_profile="sudden", is_synthetic_data=True,
        task_profiles=TASK_PROFILES[:1],
        conditions=("global_fixed", "lookup_table", "naive_service_id_cache", "cascade"),
        cascade_controller=cas,
    )
    run_wsdream2_drift_protocol(
        tmp_path, dr_storage, agent, cascade_controller=cas,
        n_trials=1, pool_size=10, n_rounds=8,
        conditions=("global_fixed", "lookup_table", "naive_service_id_cache", "cascade"),
        allow_synthetic_fallback=True,
    )
    sc_df.to_csv(runs_dir / "scalability.csv", index=False)
    mi_df.to_csv(runs_dir / "missingness.csv", index=False)
    onl_df.to_csv(runs_dir / "online_stream.csv", index=False)
    tg_df.to_csv(runs_dir / "threshold_grid.csv", index=False)
    pd.DataFrame({"temperature": [0.0, 0.7], "agreement_rate": [1.0, 0.8]}).to_csv(runs_dir / "stability_multi_temp.csv", index=False)
    pd.DataFrame({
        "threshold": [0.0, 0.5, 1.0],
        "escalation_rate": [0.0, 0.5, 1.0],
        "cascade_mean_regret": [0.05, 0.02, 0.01],
        "random_router_mean_regret": [0.05, 0.03, 0.01],
        "random_router_std": [0.01, 0.01, 0.0],
        "silent_mistake_rate": [0.1, 0.05, 0.0],
    }).to_csv(tables_dir / "cost_quality_curve.csv", index=False)

    with warnings.catch_warnings(record=True) as w_rec:
        warnings.simplefilter("always", UserWarning)
        figs = build_all_figures(runs_dir, tables_dir, figs_dir, show_titles=True, dpi=150, formats=("png",))
        mpl_warnings = [x for x in w_rec if "tight_layout" in str(x.message) or "constrained" in str(x.message)]
        assert not mpl_warnings

    assert len(figs) == 14
    for p in figs:
        assert p.exists() and p.stat().st_size > 0


def test_warm_t0_hit_rate_aligned_across_stage4():
    from cascade_qos.eval.metrics import warm_t0_hit_rate

    warm_tiers_tuning = ["index", "decision", "index", "llm", "index"]
    combined_tiers_test = ["decision", "llm", "decision"] + warm_tiers_tuning
    combined_passes_test = ["cold", "cold", "cold"] + ["warm"] * len(warm_tiers_tuning)

    r_tuning = warm_t0_hit_rate(warm_tiers_tuning)
    r_test = warm_t0_hit_rate(combined_tiers_test, combined_passes_test)
    assert r_tuning == pytest.approx(0.6)
    assert r_test == pytest.approx(r_tuning)
    assert warm_t0_hit_rate(["index"], ["cold"]) == 0.0


def test_stage_figures_save_png(tmp_path):
    import matplotlib.pyplot as plt
    from cascade_qos.analysis.stage_figures import _save_fig

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    out = _save_fig(fig, tmp_path / "test_plot", dpi=72)
    assert [p.suffix for p in out] == [".png"]
    assert (tmp_path / "test_plot.png").exists()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42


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


@pytest.fixture
def sample_pool() -> CandidatePool:
    import numpy as np
    from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

    rng = np.random.default_rng(7)
    data = rng.uniform(0.1, 0.9, size=(20, len(CLOUD_IAAS_ATTRIBUTE_COLUMNS)))
    df = pd.DataFrame(data, columns=CLOUD_IAAS_ATTRIBUTE_COLUMNS, index=[f"svc_{i}" for i in range(20)])
    return CandidatePool(df=df, attribute_cols=CLOUD_IAAS_ATTRIBUTE_COLUMNS)


def test_correlated_missingness_drops_block(sample_pool):
    from cascade_qos.eval.stress import inject_correlated_missingness

    corrupted = inject_correlated_missingness(sample_pool, col="network_gbps", frac=0.25, seed=42)
    assert corrupted.df["network_gbps"].isna().sum() >= 1
    assert sample_pool.df["network_gbps"].isna().sum() == 0
    other_cols = [c for c in sample_pool.attribute_cols if c != "network_gbps"]
    assert corrupted.df[other_cols].isna().sum().sum() == 0


def test_run_stage4_stress_dry_run(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "experiments" / "run_stage4_stress.py"
    runs_dir = tmp_path / "runs"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--dry-run",
            "--config",
            str(project_root / "config.yaml"),
            "--runs-dir",
            str(runs_dir),
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    sc_path = runs_dir / "stage4_scalability.csv"
    miss_path = runs_dir / "stage4_missingness.csv"
    onl_path = runs_dir / "stage4_online_stream.csv"
    assert sc_path.exists()
    assert miss_path.exists()
    assert onl_path.exists()

    sc_df = pd.read_csv(sc_path)
    miss_df = pd.read_csv(miss_path)
    onl_df = pd.read_csv(onl_path)

    assert set(sc_df["pool_size"].unique()) == {25, 100, 500, 2507}
    assert not sc_df["is_synthetic_data"].any()

    assert "mcar" in set(miss_df["missingness_type"].unique())
    assert "correlated" in set(miss_df["missingness_type"].unique())
    assert {0.1, 0.25}.issubset(set(miss_df["missing_fraction"].unique()))
    assert not miss_df["is_synthetic_data"].any()

    assert len(onl_df) >= 10
    assert onl_df["phase"].nunique() >= 2
    assert "cache_evictions" in onl_df.columns
    assert not onl_df["is_synthetic_data"].any()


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


def test_stage_figures_core4_disjoint_ood_preservation_and_stress(tmp_path):
    from cascade_qos.analysis.stage_figures import (
        _prepare_core4_frames,
        build_paper_artifacts,
        export_paper_tables,
    )

    # 1. _prepare_core4_frames handles disjoint seeds without crashing and annotates benchmark_split
    s1 = pd.DataFrame({
        "method": ["local_embed_nearest", "local_embed_nearest"],
        "tier": ["easy", "hard"],
        "pool_seed": [7000, 7001],
        "regret": [0.01, 0.03],
        "top1_hit": [1, 0],
        "latency_ms": [2.0, 2.5],
    })
    s2 = pd.DataFrame({
        "difficulty": ["easy", "hard"],
        "pool_seed": [7000, 7001],
        "regret": [0.005, 0.01],
        "top1_hit": [1, 1],
        "latency_ms": [300.0, 310.0],
        "t1_cost_usd": [0.00005, 0.00005],
    })
    s3 = pd.DataFrame({
        "pass_kind": ["cold", "warm"],
        "difficulty": ["easy", "hard"],
        "pool_seed": [7000, 7001],
        "tier_used": ["decision", "index"],
        "regret": [0.004, 0.008],
        "top1_hit": [1, 1],
        "latency_ms": [300.0, 2.0],
        "t1_cost_usd": [0.00005, 0.0],
        "write_back_poison": [0, 0],
    })
    s4 = pd.DataFrame({
        "method": [
            "cascade_full_t0_t1_t2", "cascade_full_t0_t1_t2", "cascade_full_t0_t1_t2",
            "agent_full_t2", "supervised_ridge_t1", "non_decoupled_llm_cascade",
        ],
        "pass_kind": ["cold", "warm", "warm", "warm", "warm", "warm"],
        "difficulty": ["easy", "hard", "hard", "hard", "hard", "hard"],
        "is_ood": [False, False, True, True, False, False],
        "pool_seed": [9999, 9999, 9999, 9999, 9999, 9999],
        "tier_used": ["decision", "index", "llm", "llm", "tier1_supervised", "large_llm"],
        "regret": [0.0, 0.001, 0.002, 0.001, 0.01, 0.003],
        "top1_hit": [1, 1, 0, 1, 0, 1],
        "latency_ms": [200.0, 2.0, 500.0, 520.0, 3.0, 600.0],
        "total_cost_usd": [0.00005, 0.0, 0.0002, 0.0002, 0.0, 0.00025],
        "write_back_poison": [0, 0, 0, 0, 0, 0],
        "fallback_triggered": [0, 0, 0, 0, 0, 0],
        "valid_weights": [True] * 6,
    })
    core4 = _prepare_core4_frames(s1, s2, s3, s4, test_seeds=[9999])
    assert all(len(v) > 0 for v in core4.values())
    assert core4["naive"]["benchmark_split"].iloc[0] == "legacy_24_tasks"
    assert core4["mixed_llm_reasoner"]["benchmark_split"].iloc[0] == "heldout_50_families"

    # 2. export_paper_tables separates OOD Hard and preserves existing OOD Hard when absent in s4_df
    runs_dir = tmp_path / "runs"
    figs_dir = tmp_path / "figs"
    tabs_dir = tmp_path / "tabs"
    runs_dir.mkdir()
    s1_abl = pd.DataFrame({
        "embedder_model": ["BAAI/bge-small-en-v1.5"],
        "method": ["local_embed_nearest"],
        "top1_hit": [0.85],
        "latency_ms": [3.0],
    })
    para_df = pd.DataFrame({
        "method": ["cascade_full_t0_t1_t2", "exact_hash_t0_t1_t2"],
        "tier_used": ["index", "decision"],
        "latency_ms": [2.0, 200.0],
        "total_cost_usd": [0.0, 0.00005],
        "regret": [0.0, 0.002],
        "fallback_triggered": [0, 0],
        "valid_weights": [True, True],
    })
    dr_df = pd.DataFrame({
        "condition": ["cascade", "lookup_table", "naive_service_id_cache", "global_fixed"],
        "round_regrets_json": ["[0.01, 0.01]"] * 4,
        "cumulative_drift_regret": [0.02, 0.01, 0.08, 0.12],
        "n_switches": [1, 1, 0, 0],
        "degrade_start_round": [1, 1, 1, 1],
        "regret": [0.01, 0.01, 0.04, 0.06],
    })
    cal_df = pd.DataFrame({
        "write_back_policy": ["gated"],
        "tau_t0": [0.85],
        "tau_t1": [0.60],
        "tau_write": [0.70],
        "write_back_poison_rate": [0.0],
    })
    locked = {
        "tau_t0_star": 0.85,
        "tau_t1_star": 0.60,
        "tau_write_crc_alpha_005": 0.5,
        "tau_write_crc_alpha_002": 0.6,
        "tau_write_crc_alpha_001": 0.7,
        "write_back_poison_rate": 0.0,
    }
    heldout_cal = {
        "pre_ece": 0.1,
        "post_ece": 0.02,
        "pre_brier": 0.05,
        "post_brier": 0.02,
        "pre_bins": [{"bin_center": 0.75, "pred_acc": 0.75, "emp_acc": 0.85, "count": 10}],
        "post_bins": [{"bin_center": 0.85, "pred_acc": 0.85, "emp_acc": 0.86, "count": 10}],
    }
    s4_summary = {
        "pareto_hypervolume": {"cascade_full_t0_t1_t2": 0.02, "supervised_ridge_t1": 0.01},
        "family_clustered_significance": {"supervised_ridge_t1": {"p_holm": 0.012, "cliffs_delta": -0.45}},
        "latency_stats": {"cascade_full_t0_t1_t2": {"p95_ms": 250.0, "p99_ms": 480.0}},
        "composite_regret_profiles": {"cascade_full_t0_t1_t2": {"cost_first": 0.05, "accuracy_first": 0.03}},
        "fallback_summary": {},
    }
    export_paper_tables(
        core4, s1_abl, s4, para_df, dr_df, locked, heldout_cal, {}, None, {}, tabs_dir, stage4_summary=s4_summary
    )
    t4_df = pd.read_csv(tabs_dir / "table4_no_query_untouched.csv")
    assert set(t4_df["Regime"]) >= {"Stable (Cold)", "Stable (Warm)", "OOD Hard"}
    assert int(t4_df.loc[t4_df["Regime"] == "OOD Hard", "Queries"].iloc[0]) == 2
    t2_df = pd.read_csv(tabs_dir / "table2_ablations_and_calibration.csv")
    assert "Supervised Ridge (T1)" in set(t2_df["Variant"])
    assert "Non-Decoupled LLM Cascade" in set(t2_df["Variant"])
    assert "Pareto HV" in t2_df.columns and "p_holm" in t2_df.columns and "Cliff's d" in t2_df.columns
    assert (tabs_dir / "table5_pareto_significance.csv").exists()

    # Preserves OOD Hard when re-exported from s4 without is_ood column
    s4_no_ood = s4.drop(columns=["is_ood"])
    export_paper_tables(
        core4, s1_abl, s4_no_ood, para_df, dr_df, locked, heldout_cal, {}, None, {}, tabs_dir, stage4_summary=s4_summary
    )
    t4_after = pd.read_csv(tabs_dir / "table4_no_query_untouched.csv")
    assert "OOD Hard" in set(t4_after["Regime"])

    # 3. build_paper_artifacts renders stress figures when optional CSVs exist and skips cleanly when absent
    s1.to_csv(runs_dir / "stage1_cloud_iaas_baselines.csv", index=False)
    s1_abl.to_csv(runs_dir / "stage1_cloud_iaas_embedder_ablation.csv", index=False)
    s2.to_csv(runs_dir / "stage2_cloud_iaas_decision_only.csv", index=False)
    s3.to_csv(runs_dir / "stage3_cloud_iaas_indexer_decision.csv", index=False)
    cal_df.to_csv(runs_dir / "stage4_calibration_grid.csv", index=False)
    s4.to_csv(runs_dir / "stage4_cloud_iaas_test.csv", index=False)
    para_df.to_csv(runs_dir / "stage4_cloud_iaas_paraphrase_ablation.csv", index=False)
    dr_df.to_csv(runs_dir / "stage4_wsdream2_real_drift.csv", index=False)
    (runs_dir / "stage4_locked_params.json").write_text(json.dumps(locked), encoding="utf-8")
    (runs_dir / "stage4_heldout_calibration.json").write_text(json.dumps(heldout_cal), encoding="utf-8")
    (runs_dir / "stage4_summary.json").write_text(json.dumps(s4_summary), encoding="utf-8")

    figs_no_stress, _ = build_paper_artifacts(runs_dir, figs_dir, tabs_dir, dpi=72)
    assert not any(p.name.startswith("fig6_") for p in figs_no_stress)

    pd.DataFrame({
        "pool_size": [25, 100, 25, 100],
        "condition": ["cascade", "cascade", "mcdm_only", "mcdm_only"],
        "latency_ms": [2.0, 5.0, 1.0, 3.0],
        "regret": [0.001, 0.002, 0.0, 0.0],
        "cost_usd_per_1k": [0.0, 0.05, 0.0, 0.0],
        "is_synthetic_data": [False] * 4,
    }).to_csv(runs_dir / "stage4_scalability.csv", index=False)
    pd.DataFrame({
        "missingness_type": ["clean", "mcar", "correlated"],
        "missing_fraction": [0.0, 0.10, 0.25],
        "regret": [0.001, 0.003, 0.006],
        "latency_ms": [2.0, 2.5, 3.0],
        "cost_usd_per_1k": [0.05, 0.05, 0.05],
        "is_synthetic_data": [False] * 3,
    }).to_csv(runs_dir / "stage4_missingness.csv", index=False)
    pd.DataFrame({
        "request_idx": [1, 2, 3],
        "phase": ["seen_burst", "paraphrase_shift", "novel_shift"],
        "rolling_t0_pct": [0.0, 50.0, 40.0],
        "rolling_t1_pct": [100.0, 50.0, 30.0],
        "rolling_t2_pct": [0.0, 0.0, 30.0],
        "cumulative_cost_savings_pct": [90.0, 92.0, 85.0],
        "regret": [0.001, 0.002, 0.004],
        "latency_ms": [5.0, 3.0, 200.0],
        "cost_usd_per_1k": [0.05, 0.0, 0.10],
        "is_synthetic_data": [False] * 3,
    }).to_csv(runs_dir / "stage4_online_stream.csv", index=False)

    figs_with_stress, tabs_with_stress = build_paper_artifacts(runs_dir, figs_dir, tabs_dir, dpi=72)
    names = {p.name for p in figs_with_stress}
    assert {"fig6_stage4_scalability.png", "fig7_stage4_missingness.png", "fig8_stage4_online_stream.png"}.issubset(names)
    assert any(p.name == "table6_stress_summary.csv" for p in tabs_with_stress)


