from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_exp(script_name: str, *args: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(PROJECT_ROOT / "experiments" / script_name), *args]
    return subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)


def test_experiments_dry_run_smoke(tmp_path):
    stable_csv = tmp_path / "runs" / "stable_dry.csv"
    drift_csv = tmp_path / "runs" / "drift_dry.csv"
    sweep_csv = tmp_path / "tables" / "cost_quality_curve.csv"
    stab_csv = tmp_path / "tables" / "stability_check.csv"

    r1 = _run_exp("legacy/run_stable.py", "--dry-run", "--n-pools", "2", "--output-csv", str(stable_csv))
    assert r1.returncode == 0, r1.stderr
    assert stable_csv.exists()

    r2 = _run_exp("legacy/run_sweep.py", "--dry-run", "--n-pools", "2", "--output-csv", str(sweep_csv))
    assert r2.returncode == 0, r2.stderr
    assert sweep_csv.exists()

    r3 = _run_exp("legacy/run_drift.py", "--dry-run", "--n-trials", "1", "--profile", "sudden", "--output-csv", str(drift_csv))
    assert r3.returncode == 0, r3.stderr
    assert drift_csv.exists()

    r4 = _run_exp("legacy/run_stability.py", "--dry-run", "--n-repeats", "2", "--n-tasks", "2", "--output-csv", str(stab_csv))
    assert r4.returncode == 0, r4.stderr
    assert stab_csv.exists()

    r5 = _run_exp("legacy/run_stress_tests.py", "--dry-run", "--output-dir", str(tmp_path / "runs"))
    assert r5.returncode == 0, r5.stderr

    r6 = _run_exp("legacy/build_artifacts.py", "--allow-synthetic")
    assert r6.returncode == 0, r6.stderr


def test_stage4_uses_cascade_controller_and_drift_reproducible(tmp_path):
    import json
    import pandas as pd
    from cascade_qos.tiers.cascade import CascadeController

    assert hasattr(CascadeController, "decide_with_caches")

    runs_dir = tmp_path / "runs"

    r_tune = _run_exp("run_stage4_tuning.py", "--dry-run", "--runs-dir", str(runs_dir))
    assert r_tune.returncode == 0, r_tune.stderr
    grid_csv = runs_dir / "stage4_calibration_grid.csv"
    locked_json = runs_dir / "stage4_locked_params.json"
    assert grid_csv.exists()
    assert locked_json.exists()
    grid_df = pd.read_csv(grid_csv)
    assert not bool(grid_df["is_synthetic_data"].any())
    assert not bool(grid_df["allow_tier2_write_back"].any())
    locked_data = json.loads(locked_json.read_text(encoding="utf-8"))
    assert locked_data["allow_tier2_write_back"] is False
    assert "tau_write_crc_alpha_005" in locked_data
    assert "tau_t1_cost_matched" in locked_data
    assert locked_data["n_train_families"] >= 1
    assert locked_data["n_cal_families"] >= 1

    r_test = _run_exp(
        "run_stage4_cascade_test.py",
        "--dry-run",
        "--n-pools",
        "4",
        "--n-stream-seeds",
        "2",
        "--runs-dir",
        str(runs_dir),
        "--locked-params",
        str(locked_json),
        "--tier2-models",
        "m1,m2",
        "--embedder-models",
        "e1,e2",
    )
    assert r_test.returncode == 0, r_test.stderr
    test_csv = runs_dir / "stage4_cloud_iaas_test.csv"
    para_csv = runs_dir / "stage4_cloud_iaas_paraphrase_ablation.csv"
    sweep_csv = runs_dir / "stage4_model_sweep.csv"
    summary_json = runs_dir / "stage4_summary.json"
    cal_json = runs_dir / "stage4_heldout_calibration.json"
    t4_csv = runs_dir / "table4_no_query_untouched.csv"
    assert test_csv.exists()
    assert para_csv.exists()
    assert sweep_csv.exists()
    assert summary_json.exists()
    assert cal_json.exists()
    assert t4_csv.exists()

    test_df = pd.read_csv(test_csv)
    assert not bool(test_df["is_synthetic_data"].any())
    assert "laya" not in set(test_df["tier_used"].astype(str))
    assert test_df["pool_seed"].nunique() == 4
    for col in ("prompt_tokens", "completion_tokens", "strategy", "mcdm_operator_regret", "oracle_utility"):
        assert col in test_df.columns
    assert set(test_df["strategy"].unique()).intersection({"topsis", "skyline_then_topsis"})
    assert float(test_df["mcdm_operator_regret"].max()) > 0.0

    sweep_df = pd.read_csv(sweep_csv)
    assert set(sweep_df["tier2_model"].unique()) == {"m1", "m2"}
    assert set(sweep_df["embedder_model"].unique()) == {"e1", "e2"}

    summary_data = json.loads(summary_json.read_text(encoding="utf-8"))
    for key in (
        "pareto_hypervolume",
        "regret_vectors",
        "composite_regret_profiles",
        "latency_stats",
        "token_summary",
        "sla_constrained_min_regret",
    ):
        assert key in summary_data
    for m_stats in summary_data["latency_stats"].values():
        assert {"p50_ms", "p95_ms", "p99_ms"}.issubset(m_stats.keys())

    cal_data = json.loads(cal_json.read_text(encoding="utf-8"))
    assert len(cal_data.get("pre_bins", [])) >= 1
    assert len(cal_data.get("post_bins", [])) >= 1

    t4_df = pd.read_csv(t4_csv)
    t4_map = dict(zip(t4_df["Regime"], t4_df["Queries"].astype(int)))
    assert set(t4_map.keys()) == {"Stable (Cold)", "Stable (Warm)", "OOD Hard"}
    assert t4_map["OOD Hard"] == int(test_df["is_ood"].sum())
    assert t4_map["Stable (Cold)"] + t4_map["Stable (Warm)"] == int((~test_df["is_ood"]).sum())

    r_drift = _run_exp(
        "run_stage4_wsdream2_drift.py",
        "--dry-run",
        "--runs-dir",
        str(runs_dir),
        "--locked-params",
        str(locked_json),
    )
    assert r_drift.returncode == 0, r_drift.stderr
    drift_csv = runs_dir / "stage4_wsdream2_real_drift.csv"
    assert drift_csv.exists()
    drift_df = pd.read_csv(drift_csv)
    assert not bool(drift_df["is_synthetic_data"].any())
    assert "laya" not in set(drift_df["tier"].astype(str))
    assert all("laya" not in str(t) for t in drift_df["tiers_json"])

    r_stab = _run_exp("run_stage4_stability.py", "--dry-run", "--runs-dir", str(runs_dir))
    assert r_stab.returncode == 0, r_stab.stderr
    stab_csv = runs_dir / "stage4_cloud_iaas_stability.csv"
    assert stab_csv.exists()
    stab_df = pd.read_csv(stab_csv)
    assert not bool(stab_df["is_synthetic_data"].any())

    if (PROJECT_ROOT / "results" / "runs" / "stage1_cloud_iaas_baselines.csv").exists():
        r_fig = subprocess.run(
            [
                sys.executable,
                "-m",
                "cascade_qos.analysis.stage_figures",
                "--runs-dir",
                str(PROJECT_ROOT / "results" / "runs"),
                "--figures-dir",
                str(tmp_path / "fig_s"),
                "--tables-dir",
                str(tmp_path / "tab_s"),
                "--paper-figures-dir",
                str(tmp_path / "fig_p"),
                "--paper-tables-dir",
                str(tmp_path / "tab_p"),
                "--dpi",
                "100",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert r_fig.returncode == 0, r_fig.stderr
        assert (tmp_path / "fig_p" / "fig5_wsdream2_real_drift.png").exists()
        assert (tmp_path / "tab_p" / "table3_drift_summary.tex").exists()

