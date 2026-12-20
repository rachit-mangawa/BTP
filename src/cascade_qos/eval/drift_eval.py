"""Drift evaluation protocols (synthetic K=1 and WS-DREAM #2 real drift)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.tasks import (
    GLOBAL_FIXED_WEIGHTS,
    TASK_LOOKUP_TABLE,
    TASK_PROFILES,
    get_lookup_weights,
)
from cascade_qos.eval.drift import find_common_top_choice, simulate_drift_sequence
from cascade_qos.eval.metrics import adaptation_lag, cumulative_drift_regret
from cascade_qos.eval.stable import _execute_trials
from cascade_qos.eval.storage import ExperimentStorage
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.tier2_llm import AgentController
from cascade_qos.types import CandidatePool, HeldOutTask, TaskProfile

DRIFT_CONDITIONS = (
    "global_fixed",
    "lookup_table",
    "naive_service_id_cache",
    "agent_weights_only",
    "agent_full",
    "cascade",
)
DRIFT_KEY_COLUMNS = ["task_key", "trial_seed", "condition", "profile"]
DRIFT_RESULT_FIELDS = [
    "task_key",
    "trial_seed",
    "condition",
    "target_service_id",
    "degrade_start_round",
    "n_rounds",
    "profile",
    "lag_rounds",
    "censored",
    "trace_json",
    "round_regrets_json",
    "cumulative_drift_regret",
    "tier",
    "tier1_confidence",
    "tiers_json",
    "is_synthetic_data",
    "n_switches",
]


def run_drift_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    storage: ExperimentStorage,
    agent_controller: AgentController,
    n_trials: int = 5,
    pool_size: int = 20,
    n_rounds: int = 16,
    degrade_start_round: int = 6,
    degradation_profile: str = "sudden",
    degradation_magnitude: float = 0.75,
    static_reevaluation_period: int = 1,
    max_seed_attempts_for_consensus: int = 25,
    base_seed: int = 5000,
    is_synthetic_data: bool = False,
    task_profiles: Sequence[TaskProfile] = TASK_PROFILES,
    degraded_attributes_by_profile: Dict[str, List[str]] | None = None,
    conditions: Sequence[str] = ("global_fixed", "lookup_table", "agent_weights_only", "agent_full"),
    drift_alert_fn: Optional[Callable[[pd.DataFrame, int], bool]] = None,
    cascade_controller: Optional[CascadeController] = None,
    held_out_tasks: Sequence[HeldOutTask] = (),
) -> pd.DataFrame:
    """Run controlled drift protocol under equal re-evaluation cadence (K=1)."""

    def _make_decide_fn(
        condition: str,
        task_desc: str,
        lookup_w: Dict[str, float],
        round_tiers: List[str],
        round_confs: List[Optional[float]],
    ) -> Tuple[Callable[[pd.DataFrame], object], int]:
        if condition == "cascade" and cascade_controller is None:
            raise ValueError("cascade_controller is required when condition='cascade'")

        def _baseline_fn(p: pd.DataFrame, w: Dict[str, float]) -> object:
            round_tiers.append("baseline")
            round_confs.append(None)
            return topsis(CandidatePool(p, attribute_cols), w).sort_values(ascending=False).index[0]

        def _agent_fn(p: pd.DataFrame, so: Optional[str]) -> object:
            round_tiers.append("llm")
            round_confs.append(None)
            return agent_controller.decide(task_desc, CandidatePool(p, attribute_cols), strategy_override=so).top_service_id()

        def _cascade_fn(p: pd.DataFrame) -> object:
            dec = cascade_controller.decide(task_desc, CandidatePool(p, attribute_cols))  # type: ignore[union-attr]
            round_tiers.append(dec.tier)
            round_confs.append(dec.tier1_confidence)
            return dec.top_service_id()

        cached_sid: List[object] = []

        def _naive_cache_fn(p: pd.DataFrame) -> object:
            round_tiers.append("naive_cache")
            round_confs.append(None)
            if not cached_sid:
                cached_sid.append(topsis(CandidatePool(p, attribute_cols), lookup_w).sort_values(ascending=False).index[0])
            return cached_sid[0]

        builders: Dict[str, Tuple[Callable[[pd.DataFrame], object], int]] = {
            "global_fixed": (lambda p: _baseline_fn(p, GLOBAL_FIXED_WEIGHTS), static_reevaluation_period),
            "lookup_table": (lambda p: _baseline_fn(p, lookup_w), static_reevaluation_period),
            "naive_service_id_cache": (_naive_cache_fn, 1),
            "agent_weights_only": (lambda p: _agent_fn(p, "topsis"), 1),
            "agent_full": (lambda p: _agent_fn(p, None), 1),
            "cascade": (_cascade_fn, 1),
        }
        if condition not in builders:
            raise ValueError(f"unknown condition: {condition}")
        return builders[condition]

    def _run_trial(task_key, task_desc, ref_profile_key, is_held_out, trial_i, default_degraded):
        trial_seed = base_seed + trial_i
        lookup_w = get_lookup_weights(task_desc) if is_held_out else TASK_LOOKUP_TABLE[ref_profile_key]

        if all(
            not storage.should_run({
                "task_key": task_key,
                "trial_seed": trial_seed,
                "condition": c,
                "profile": degradation_profile,
            })
            for c in conditions
        ):
            return

        pool, target = None, None
        for attempt in range(max_seed_attempts_for_consensus):
            candidate_pool = CandidatePool(
                sample_candidate_pool(normalized_df, n=pool_size, seed=trial_seed * 1000 + attempt),
                attribute_cols,
            )
            t = find_common_top_choice(
                candidate_pool,
                {
                    "global_fixed": lambda p: topsis(p, GLOBAL_FIXED_WEIGHTS),
                    "lookup_table": lambda p, lw=lookup_w: topsis(p, lw),
                },
            )
            if t is not None:
                pool, target = candidate_pool, t
                break
        if pool is None:
            return

        seq = simulate_drift_sequence(
            pool.df,
            attribute_cols,
            target_service_id=target,
            degraded_attributes=default_degraded,
            n_rounds=n_rounds,
            degrade_start_round=degrade_start_round,
            profile=degradation_profile,
            magnitude=degradation_magnitude,
            seed=trial_seed,
        )

        ref_w = TASK_LOOKUP_TABLE[ref_profile_key]
        w_vec = np.array([ref_w[c] for c in attribute_cols], dtype=float)
        round_ref_scores = [
            pd.Series(p_df.loc[:, list(attribute_cols)].to_numpy(dtype=float) @ w_vec, index=p_df.index)
            for p_df in seq.pools
        ]

        for condition in conditions:
            if not storage.should_run({
                "task_key": task_key,
                "trial_seed": trial_seed,
                "condition": condition,
                "profile": degradation_profile,
            }):
                continue

            round_tiers: List[str] = []
            round_confs: List[Optional[float]] = []
            decide_fn, reeval = _make_decide_fn(condition, task_desc, lookup_w, round_tiers, round_confs)

            result = adaptation_lag(
                seq.pools,
                target,
                degrade_start_round,
                decide_fn,
                reevaluation_period=reeval,
                drift_alert_fn=drift_alert_fn,
            )

            trace = result.active_recommendation_trace
            n_switches = sum(1 for i in range(1, len(trace)) if trace[i] != trace[i - 1]) if trace else 0
            round_regrets = [
                float(ref_s.max() - ref_s.loc[trace[r_idx]])
                for r_idx, ref_s in enumerate(round_ref_scores)
            ]
            cum_drift_reg = cumulative_drift_regret(round_regrets, start_round=degrade_start_round)

            storage.record({
                "task_key": task_key,
                "trial_seed": trial_seed,
                "condition": condition,
                "target_service_id": target,
                "degrade_start_round": degrade_start_round,
                "n_rounds": n_rounds,
                "profile": degradation_profile,
                "lag_rounds": result.lag_rounds if result.lag_rounds is not None else "",
                "censored": result.censored,
                "trace_json": str(trace),
                "round_regrets_json": json.dumps(round_regrets),
                "cumulative_drift_regret": cum_drift_reg,
                "tier": round_tiers[0] if round_tiers else "",
                "tier1_confidence": round_confs[0] if round_confs else None,
                "tiers_json": json.dumps(round_tiers),
                "is_synthetic_data": is_synthetic_data,
                "n_switches": n_switches,
            })

    profile_by_key = {p.key: p for p in TASK_PROFILES}
    drift_tasks = []
    for profile in task_profiles:
        deg = (degraded_attributes_by_profile or {}).get(
            profile.key, profile.dominant_attributes[:2] or profile.dominant_attributes
        )
        drift_tasks.append((profile.key, profile.description, profile.key, False, deg))
    for i, t in enumerate(held_out_tasks):
        ref_p = profile_by_key.get(t.nearest_profile_key)
        deg = (ref_p.dominant_attributes[:2] or ref_p.dominant_attributes) if ref_p else list(attribute_cols[:2])
        drift_tasks.append((f"held_out_{i}", t.description, t.nearest_profile_key, True, deg))

    trials = [
        (lambda tk=tk, td=td, rpk=rpk, is_ho=is_ho, t_i=trial_i, d=deg:
         _run_trial(tk, td, rpk, is_ho, t_i, d))
        for tk, td, rpk, is_ho, deg in drift_tasks
        for trial_i in range(n_trials)
    ]
    _execute_trials(trials, max_workers=1 if cascade_controller is not None else 10)
    return storage.load_all()


def run_wsdream2_drift_protocol(
    data_dir: Path | str,
    storage: ExperimentStorage,
    agent_controller: AgentController,
    cascade_controller: Optional[CascadeController] = None,
    n_trials: int = 3,
    pool_size: int = 20,
    n_rounds: int = 20,
    base_seed: int = 9500,
    conditions: Sequence[str] = ("global_fixed", "lookup_table", "naive_service_id_cache", "agent_full", "cascade"),
    allow_synthetic_fallback: bool = True,
) -> pd.DataFrame:
    from cascade_qos.data.preprocessing import normalize_benefit_oriented
    from cascade_qos.data.tasks import WSDREAM_ATTRIBUTE_COLUMNS, WSDREAM_GLOBAL_FIXED_WEIGHTS, WSDREAM_TASK_LOOKUP_TABLE, WSDREAM_TASK_PROFILES, get_wsdream_lookup_weights
    from cascade_qos.data.wsdream import load_wsdream_dataset2_long
    from cascade_qos.eval.drift import wsdream2_to_drift_sequence

    ws2_dir = Path(data_dir) / "raw" / "wsdream2"
    has_raw = (ws2_dir / "rtdata.txt").exists() and (ws2_dir / "tpdata.txt").exists()
    is_synth = not has_raw

    if has_raw:
        rt_df = load_wsdream_dataset2_long(ws2_dir / "rtdata.txt", "response_time")
        tp_df = load_wsdream_dataset2_long(ws2_dir / "tpdata.txt", "throughput")
        rt_users = wsdream2_to_drift_sequence(rt_df, list(range(min(100, pool_size * 3))), value_col="response_time")
        tp_users = wsdream2_to_drift_sequence(tp_df, list(range(min(100, pool_size * 3))), value_col="throughput")
        common_users = sorted(set(rt_users.keys()) & set(tp_users.keys()))
        if not common_users:
            has_raw = False
            is_synth = True

    if not has_raw and not allow_synthetic_fallback:
        raise FileNotFoundError(f"WS-DREAM #2 raw files not found at {ws2_dir}")

    rng = np.random.default_rng(base_seed)
    ws_attrs = WSDREAM_ATTRIBUTE_COLUMNS
    degrade_start = max(1, n_rounds // 3)

    for prof in WSDREAM_TASK_PROFILES:
        ref_w = WSDREAM_TASK_LOOKUP_TABLE[prof.key]
        w_vec = np.array([ref_w[c] for c in ws_attrs], dtype=float)
        for trial_i in range(n_trials):
            trial_seed = base_seed + trial_i
            if all(
                not storage.should_run({
                    "task_key": prof.key,
                    "trial_seed": trial_seed,
                    "condition": c,
                    "profile": "wsdream2",
                })
                for c in conditions
            ):
                continue

            pools: List[pd.DataFrame] = []
            if has_raw:
                uid = common_users[trial_i % len(common_users)]
                rt_mat = rt_users[uid].iloc[:n_rounds, :pool_size]
                tp_mat = tp_users[uid].iloc[:n_rounds, :pool_size]
                for r_idx in range(min(n_rounds, len(rt_mat), len(tp_mat))):
                    raw_p = pd.DataFrame({
                        "response_time": rt_mat.iloc[r_idx].to_numpy(dtype=float),
                        "throughput": tp_mat.iloc[r_idx].to_numpy(dtype=float),
                    }, index=[f"ws_{sid}" for sid in rt_mat.columns])
                    raw_p = raw_p.fillna(raw_p.median()).fillna(0.5)
                    pools.append(normalize_benefit_oriented(raw_p, ws_attrs, cost_attributes=["response_time"]))
            else:
                base_p = pd.DataFrame({
                    "response_time": rng.uniform(0.2, 0.95, size=pool_size),
                    "throughput": rng.uniform(0.2, 0.95, size=pool_size),
                }, index=[f"ws_{i:03d}" for i in range(pool_size)])
                for r_idx in range(n_rounds):
                    snap = base_p.copy()
                    if r_idx >= degrade_start:
                        drift_noise = rng.normal(0.0, 0.08, size=pool_size)
                        snap["response_time"] = np.clip(snap["response_time"] + drift_noise, 0.0, 1.0)
                        snap["throughput"] = np.clip(snap["throughput"] - drift_noise, 0.0, 1.0)
                        if r_idx == degrade_start:
                            top0 = topsis(CandidatePool(base_p, ws_attrs), ref_w).sort_values(ascending=False).index[0]
                            snap.loc[top0, ws_attrs] *= 0.25
                            base_p = snap.copy()
                    pools.append(snap)

            if len(pools) < 2:
                continue
            target = topsis(CandidatePool(pools[0], ws_attrs), ref_w).sort_values(ascending=False).index[0]
            round_ref_scores = [
                pd.Series(p_df.loc[:, list(ws_attrs)].to_numpy(dtype=float) @ w_vec, index=p_df.index)
                for p_df in pools
            ]
            lu_w = get_wsdream_lookup_weights(prof.key)

            for cond in conditions:
                if not storage.should_run({
                    "task_key": prof.key,
                    "trial_seed": trial_seed,
                    "condition": cond,
                    "profile": "wsdream2",
                }):
                    continue
                tiers_list: List[str] = []
                cached_id: List[object] = []
                trace: List[object] = []
                for p_df in pools:
                    cp = CandidatePool(p_df, ws_attrs)
                    if cond == "global_fixed":
                        tiers_list.append("baseline")
                        trace.append(topsis(cp, WSDREAM_GLOBAL_FIXED_WEIGHTS).sort_values(ascending=False).index[0])
                    elif cond == "lookup_table":
                        tiers_list.append("baseline")
                        trace.append(topsis(cp, lu_w).sort_values(ascending=False).index[0])
                    elif cond == "naive_service_id_cache":
                        tiers_list.append("naive_cache")
                        if not cached_id:
                            cached_id.append(topsis(cp, lu_w).sort_values(ascending=False).index[0])
                        trace.append(cached_id[0])
                    elif cond == "agent_full":
                        tiers_list.append("llm")
                        dec = agent_controller.decide(prof.description, cp)
                        trace.append(dec.top_service_id())
                    elif cond == "cascade" and cascade_controller is not None:
                        dec = cascade_controller.decide(prof.description, cp)
                        tiers_list.append(dec.tier)
                        trace.append(dec.top_service_id())

                round_regrets = [float(rs.max() - rs.loc[trace[ri]]) for ri, rs in enumerate(round_ref_scores)]
                cum_reg = cumulative_drift_regret(round_regrets, start_round=degrade_start)
                lag = next((i - degrade_start for i in range(degrade_start, len(trace)) if trace[i] != target), None)
                storage.record({
                    "task_key": prof.key,
                    "trial_seed": trial_seed,
                    "condition": cond,
                    "target_service_id": target,
                    "degrade_start_round": degrade_start,
                    "n_rounds": len(pools),
                    "profile": "wsdream2",
                    "lag_rounds": lag if lag is not None else "",
                    "censored": lag is None,
                    "trace_json": str(trace),
                    "round_regrets_json": json.dumps(round_regrets),
                    "cumulative_drift_regret": cum_reg,
                    "tier": tiers_list[0] if tiers_list else "",
                    "tier1_confidence": None,
                    "tiers_json": json.dumps(tiers_list),
                    "is_synthetic_data": is_synth,
                    "n_switches": sum(1 for i in range(1, len(trace)) if trace[i] != trace[i - 1]),
                })
    return storage.load_all()
