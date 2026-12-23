from __future__ import annotations

import json

import pandas as pd
import pytest


def test_warm_t0_hit_rate_aligned_across_stage4():
    from scripts.eval.metrics import warm_t0_hit_rate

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
    from scripts.analysis.stage_figures import _save_fig

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    out = _save_fig(fig, tmp_path / "test_plot", dpi=72)
    assert [p.suffix for p in out] == [".png"]
    assert (tmp_path / "test_plot.png").exists()
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["ps.fonttype"] == 42


def test_stage_figures_core4_disjoint_ood_preservation_and_stress(tmp_path):
    from scripts.analysis.stage_figures import (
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
    cal_df.to_csv(runs_dir / "calibration_grid.csv", index=False)
    s4.to_csv(runs_dir / "cloud_iaas_test.csv", index=False)
    para_df.to_csv(runs_dir / "paraphrase_ablation.csv", index=False)
    dr_df.to_csv(runs_dir / "wsdream2_real_drift.csv", index=False)
    (runs_dir / "locked_params.json").write_text(json.dumps(locked), encoding="utf-8")
    (runs_dir / "heldout_calibration.json").write_text(json.dumps(heldout_cal), encoding="utf-8")
    (runs_dir / "summary.json").write_text(json.dumps(s4_summary), encoding="utf-8")

    figs_no_stress, _ = build_paper_artifacts(runs_dir, figs_dir, tabs_dir, dpi=72)
    assert not any(p.name.startswith("fig6_") for p in figs_no_stress)

    pd.DataFrame({
        "pool_size": [25, 100, 25, 100],
        "condition": ["cascade", "cascade", "mcdm_only", "mcdm_only"],
        "latency_ms": [2.0, 5.0, 1.0, 3.0],
        "regret": [0.001, 0.002, 0.0, 0.0],
        "cost_usd_per_1k": [0.0, 0.05, 0.0, 0.0],
        "is_synthetic_data": [False] * 4,
    }).to_csv(runs_dir / "scalability.csv", index=False)
    pd.DataFrame({
        "missingness_type": ["clean", "mcar", "correlated"],
        "missing_fraction": [0.0, 0.10, 0.25],
        "regret": [0.001, 0.003, 0.006],
        "latency_ms": [2.0, 2.5, 3.0],
        "cost_usd_per_1k": [0.05, 0.05, 0.05],
        "is_synthetic_data": [False] * 3,
    }).to_csv(runs_dir / "missingness.csv", index=False)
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
    }).to_csv(runs_dir / "online_stream.csv", index=False)

    figs_with_stress, tabs_with_stress = build_paper_artifacts(runs_dir, figs_dir, tabs_dir, dpi=72)
    names = {p.name for p in figs_with_stress}
    assert {"fig6_scalability.png", "fig7_missingness.png", "fig8_online_stream.png"}.issubset(names)
    assert any(p.name == "table6_stress_summary.csv" for p in tabs_with_stress)
