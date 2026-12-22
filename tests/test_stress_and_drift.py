from __future__ import annotations

import json

import pandas as pd
import pytest

from cascade_qos.analysis.figures import build_all_figures
from cascade_qos.analysis.tables import build_all_tables
from cascade_qos.data.tasks import HELD_OUT_TASKS, TASK_PROFILES
from cascade_qos.eval.drift import find_common_top_choice, make_drift_alert_fn, simulate_drift_sequence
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
from cascade_qos.eval.stress import run_stability_protocol
from cascade_qos.tiers.backends import MockBackend
from cascade_qos.tiers.reasoners import AgentController, DirectWeightReasoner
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
    if not (project_root / "data" / "raw" / "cloud_iaas" / "aws.json").exists():
        import pytest
        pytest.skip("Real Cloud IaaS data not present (gitignored in CI)")
    script_path = project_root / "scripts" / "06_eval_stress.py"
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
