"""Stable evaluation protocol (cold/warm passes) and shared trial helpers."""
from __future__ import annotations

import concurrent.futures
import json
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.tasks import (
    GLOBAL_FIXED_WEIGHTS,
    HELD_OUT_TASKS,
    PARAPHRASED_TASKS,
    TASK_LOOKUP_TABLE,
    TASK_PROFILES,
    get_lookup_weights,
)
from cascade_qos.eval.metrics import (
    attribute_failure_mode,
    ndcg_at_k,
    regret,
    selected_service_qos,
    weight_cosine_similarity,
    weight_mae,
)
from cascade_qos.eval.storage import ExperimentStorage
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.mcdm.weighted_sum import weighted_sum
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier2_llm import AgentController
from cascade_qos.types import CandidatePool, HeldOutTask, TaskProfile

STABLE_CONDITIONS = ("global_fixed", "lookup_table", "agent_weights_only", "agent_full", "cascade")
STABLE_KEY_COLUMNS = ["task_key", "pool_seed", "condition", "pass_idx"]
STABLE_RESULT_FIELDS = [
    "task_key",
    "task_kind",
    "task_description",
    "pool_seed",
    "condition",
    "pass_idx",
    "pass_kind",
    "regret",
    "top1_hit",
    "ndcg_at_5",
    "weight_cosine_sim",
    "weight_mae_json",
    "achieved_qos_json",
    "oracle_qos_json",
    "failure_mode",
    "tier",
    "tier1_confidence",
    "fallback_triggered",
    "latency_seconds",
    "routing_overhead_seconds",
    "api_calls",
    "top_service_id",
    "strategy",
    "weights_json",
    "is_synthetic_data",
    "prompt_tokens",
    "completion_tokens",
]


def _execute_trials(trials: Sequence[Callable[[], None]], max_workers: int) -> None:
    if max_workers <= 1:
        for t in trials:
            t()
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(t) for t in trials]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def _baseline_result(pool: CandidatePool, weights: Dict[str, float]) -> dict:
    scores = topsis(pool, weights)
    return {
        "scores": scores,
        "fallback": False,
        "latency": 0.0,
        "routing_overhead": 0.0,
        "api_calls": 0,
        "top_id": scores.sort_values(ascending=False).index[0],
        "strategy": "topsis",
        "weights": dict(weights),
        "w_json": json.dumps(weights),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "tier": "baseline",
        "tier1_confidence": None,
    }


def _controller_result(dec, tier: str, tier1_confidence: Optional[float]) -> dict:
    return {
        "scores": dec.ranking,
        "fallback": dec.fallback_triggered,
        "latency": dec.latency_seconds,
        "routing_overhead": float(getattr(dec, "routing_overhead_seconds", 0.0)),
        "api_calls": dec.api_calls,
        "top_id": dec.top_service_id(),
        "strategy": dec.strategy,
        "weights": dict(dec.weights),
        "w_json": json.dumps(dec.weights),
        "prompt_tokens": dec.prompt_tokens,
        "completion_tokens": dec.completion_tokens,
        "tier": tier,
        "tier1_confidence": tier1_confidence,
    }


def run_stable_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    storage: ExperimentStorage,
    agent_controller: AgentController,
    n_pools: int = 30,
    pool_size: int = 20,
    base_seed: int = 1000,
    is_synthetic_data: bool = False,
    task_profiles: Sequence[TaskProfile] = TASK_PROFILES,
    held_out_tasks: Sequence[HeldOutTask] = HELD_OUT_TASKS,
    conditions: Sequence[str] = ("global_fixed", "lookup_table", "agent_weights_only", "agent_full"),
    global_fixed_weights: Optional[Dict[str, float]] = None,
    lookup_table: Optional[Dict[str, Dict[str, float]]] = None,
    lookup_weights_fn: Optional[Callable[[str], Dict[str, float]]] = None,
    n_passes: int = 2,
    cascade_controller: Optional[CascadeController] = None,
    include_paraphrased_warm: bool = False,
    paraphrases_per_task: int = 2,
    silent_mistake_regret_threshold: float = 0.05,
) -> pd.DataFrame:
    """Run stable-condition benchmark across passes (pass 0 = cold, pass 1+ = warm)."""
    global_fixed_weights = global_fixed_weights if global_fixed_weights is not None else GLOBAL_FIXED_WEIGHTS
    lookup_table = lookup_table if lookup_table is not None else TASK_LOOKUP_TABLE
    lookup_weights_fn = lookup_weights_fn if lookup_weights_fn is not None else get_lookup_weights

    base_tasks: List[Tuple[str, str, str]] = [
        (p.key, "profile", p.description) for p in task_profiles
    ] + [(f"held_out_{i}", "held_out", t.description) for i, t in enumerate(held_out_tasks)]

    ref_by_key: Dict[str, dict] = {p.key: lookup_table[p.key] for p in task_profiles}
    for i, t in enumerate(held_out_tasks):
        ref_by_key[f"held_out_{i}"] = lookup_table[t.nearest_profile_key]

    para_tasks: List[Tuple[str, str, str]] = []
    if include_paraphrased_warm:
        for p in task_profiles:
            for pi, pdesc in enumerate(PARAPHRASED_TASKS.get(p.key, [])[:paraphrases_per_task]):
                pkey = f"{p.key}_para_{pi}"
                para_tasks.append((pkey, "paraphrased", pdesc))
                ref_by_key[pkey] = lookup_table[p.key]

    def _run_one(task_key, task_kind, task_description, seed, condition, ref_weights, pass_idx):
        if not storage.should_run({
            "task_key": task_key,
            "pool_seed": seed,
            "condition": condition,
            "pass_idx": pass_idx,
        }):
            return

        pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=seed), attribute_cols)
        if condition == "cascade" and cascade_controller is None:
            raise ValueError("cascade_controller is required when condition='cascade'")

        lookup_arg = task_key if task_kind == "profile" else task_description
        if task_kind == "paraphrased":
            lookup_arg = task_key.split("_para_")[0]

        dispatch: Dict[str, Callable[[], dict]] = {
            "global_fixed": lambda: _baseline_result(pool, global_fixed_weights),
            "lookup_table": lambda: _baseline_result(pool, lookup_weights_fn(lookup_arg)),
            "agent_weights_only": lambda: _controller_result(
                agent_controller.decide(task_description, pool, strategy_override="topsis"), "llm", None
            ),
            "agent_full": lambda: _controller_result(
                agent_controller.decide(task_description, pool), "llm", None
            ),
            "cascade": lambda: (lambda dec: _controller_result(dec, dec.tier, dec.tier1_confidence))(
                cascade_controller.decide(task_description, pool)  # type: ignore[union-attr]
            ),
        }
        if condition not in dispatch:
            raise ValueError(f"unknown condition: {condition}")
        res = dispatch[condition]()

        r = regret(pool.df, res["scores"], ref_weights, attribute_cols)
        ndcg5 = ndcg_at_k(pool.df, res["scores"], ref_weights, attribute_cols, k=5)
        cos_sim = weight_cosine_similarity(res["weights"], ref_weights, attribute_cols)
        w_mae = weight_mae(res["weights"], ref_weights, attribute_cols)
        ach_qos = selected_service_qos(pool.df, res["scores"], attribute_cols)
        oracle_scores = weighted_sum(pool, ref_weights)
        ora_qos = selected_service_qos(pool.df, oracle_scores, attribute_cols)
        f_mode = attribute_failure_mode(
            res["tier"],
            r,
            res["weights"],
            ref_weights,
            res["strategy"],
            "weighted_sum",
            attribute_cols,
            regret_threshold=silent_mistake_regret_threshold,
        )
        storage.record({
            "task_key": task_key,
            "task_kind": task_kind,
            "task_description": task_description,
            "pool_seed": seed,
            "condition": condition,
            "pass_idx": pass_idx,
            "pass_kind": "cold" if pass_idx == 0 else "warm",
            "regret": r,
            "top1_hit": bool(r <= 1e-9),
            "ndcg_at_5": ndcg5,
            "weight_cosine_sim": cos_sim,
            "weight_mae_json": json.dumps(w_mae),
            "achieved_qos_json": json.dumps(ach_qos),
            "oracle_qos_json": json.dumps(ora_qos),
            "failure_mode": f_mode,
            "tier": res["tier"],
            "tier1_confidence": res["tier1_confidence"],
            "fallback_triggered": res["fallback"],
            "latency_seconds": res["latency"],
            "routing_overhead_seconds": res["routing_overhead"],
            "api_calls": res["api_calls"],
            "top_service_id": res["top_id"],
            "strategy": res["strategy"],
            "weights_json": res["w_json"],
            "is_synthetic_data": is_synthetic_data,
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
        })

    cold_warm_seed_records: Dict[str, Tuple[str, Dict[str, float], str]] = {}

    def _run_cold_isolated_cascade(task_key: str, task_description: str, pool: CandidatePool) -> dict:
        assert cascade_controller is not None
        with tempfile.TemporaryDirectory() as cold_tmp:
            cold_idx = SemanticIndex(Path(cold_tmp) / "cold.db", cascade_controller.semantic_index.embedder)
            cold_ctrl = CascadeController(
                agent_controller=cascade_controller.agent_controller,
                semantic_index=cold_idx,
                system1_model=cascade_controller.system1_model,
                similarity_threshold=cascade_controller.similarity_threshold,
                confidence_threshold=cascade_controller.confidence_threshold,
                write_back_tier1=False,
            )
            dec = cold_ctrl.decide(task_description, pool)
            if task_key not in cold_warm_seed_records and not dec.fallback_triggered:
                if dec.tier == "llm" or cascade_controller.write_back_tier1:
                    cold_warm_seed_records[task_key] = (task_description, dict(dec.weights), dec.strategy)
            return _controller_result(dec, dec.tier, dec.tier1_confidence)

    for pass_idx in range(n_passes):
        pass_tasks = base_tasks + (para_tasks if pass_idx >= 1 else [])
        trials = []
        for tk, tkind, td in pass_tasks:
            for pi in range(n_pools):
                s = base_seed + pi
                rw = ref_by_key[tk]
                for cond in conditions:
                    if pass_idx == 0 and cond == "cascade" and cascade_controller is not None:
                        def _cold_task(tk=tk, tkind=tkind, td=td, s=s, rw=rw, p_idx=pass_idx):
                            if not storage.should_run({
                                "task_key": tk,
                                "pool_seed": s,
                                "condition": "cascade",
                                "pass_idx": p_idx,
                            }):
                                return
                            pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=s), attribute_cols)
                            res = _run_cold_isolated_cascade(tk, td, pool)
                            r = regret(pool.df, res["scores"], rw, attribute_cols)
                            ndcg5 = ndcg_at_k(pool.df, res["scores"], rw, attribute_cols, k=5)
                            cos_sim = weight_cosine_similarity(res["weights"], rw, attribute_cols)
                            w_mae = weight_mae(res["weights"], rw, attribute_cols)
                            ach_qos = selected_service_qos(pool.df, res["scores"], attribute_cols)
                            oracle_scores = weighted_sum(pool, rw)
                            ora_qos = selected_service_qos(pool.df, oracle_scores, attribute_cols)
                            f_mode = attribute_failure_mode(
                                res["tier"], r, res["weights"], rw, res["strategy"], "weighted_sum",
                                attribute_cols, regret_threshold=silent_mistake_regret_threshold,
                            )
                            storage.record({
                                "task_key": tk, "task_kind": tkind, "task_description": td,
                                "pool_seed": s, "condition": "cascade", "pass_idx": p_idx,
                                "pass_kind": "cold", "regret": r, "top1_hit": bool(r <= 1e-9),
                                "ndcg_at_5": ndcg5, "weight_cosine_sim": cos_sim,
                                "weight_mae_json": json.dumps(w_mae), "achieved_qos_json": json.dumps(ach_qos),
                                "oracle_qos_json": json.dumps(ora_qos), "failure_mode": f_mode,
                                "tier": res["tier"], "tier1_confidence": res["tier1_confidence"],
                                "fallback_triggered": res["fallback"], "latency_seconds": res["latency"],
                                "routing_overhead_seconds": res["routing_overhead"], "api_calls": res["api_calls"],
                                "top_service_id": res["top_id"], "strategy": res["strategy"],
                                "weights_json": res["w_json"], "is_synthetic_data": is_synthetic_data,
                                "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                            })
                        trials.append(_cold_task)
                    else:
                        trials.append(
                            lambda tk=tk, tkind=tkind, td=td, s=s, c=cond, rw=rw, p_idx=pass_idx:
                            _run_one(tk, tkind, td, s, c, rw, p_idx)
                        )
        _execute_trials(trials, max_workers=1 if cascade_controller is not None else 10)
        if pass_idx == 0 and cascade_controller is not None:
            for _, (desc, w, strat) in cold_warm_seed_records.items():
                cascade_controller.semantic_index.add(desc, w, strat)
    return storage.load_all()
