from __future__ import annotations

import json

import pandas as pd
import pytest

from cascade_qos.analysis.figures import build_all_figures
from cascade_qos.data.tasks import HELD_OUT_TASKS, TASK_LOOKUP_TABLE, TASK_PROFILES
from cascade_qos.eval.drift_eval import (
    DRIFT_KEY_COLUMNS,
    DRIFT_RESULT_FIELDS,
    run_drift_protocol,
)
from cascade_qos.eval.stable import (
    STABLE_KEY_COLUMNS,
    STABLE_RESULT_FIELDS,
    run_stable_protocol,
)
from cascade_qos.eval.storage import CsvStorage
from cascade_qos.tiers.backends import MockBackend
from cascade_qos.tiers.reasoners import AgentController, DirectWeightReasoner
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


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
    from cascade_qos.eval.drift_eval import run_wsdream2_drift_protocol
    from cascade_qos.eval.stress import (
        run_missingness_protocol,
        run_online_stream_protocol,
        run_scalability_protocol,
        run_threshold_grid_protocol,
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
