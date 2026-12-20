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
