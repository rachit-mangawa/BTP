"""Stress-test evaluation protocols: stability, scalability, missingness, online stream, threshold grid."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cascade_qos.data.preprocessing import impute_missing, inject_missingness, sample_candidate_pool
from cascade_qos.data.tasks import (
    HELD_OUT_TASKS,
    PARAPHRASED_TASKS,
    TASK_LOOKUP_TABLE,
    TASK_PROFILES,
)
from cascade_qos.eval.metrics import dollar_cost_per_1k, regret, stability
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.reasoners import AgentController
from cascade_qos.types import CandidatePool


@dataclass
class StabilityResult:
    service_stability: float
    weight_variance: float
    top_service_ids: List[object]
    weights_list: List[Dict[str, float]]


def run_stability_protocol(
    agent_controller: AgentController,
    task_description: str,
    pool: CandidatePool,
    n_repeats: int = 5,
    strategy_override: Optional[str] = None,
) -> StabilityResult:
    """Measure output stability across repeated identical prompts (§4.1)."""
    top_ids: List[object] = []
    weights_list: List[Dict[str, float]] = []
    for _ in range(n_repeats):
        dec = agent_controller.decide(
            task_description,
            pool,
            strategy_override=strategy_override,
            use_memory=False,
            use_cache=False,
        )
        top_ids.append(dec.top_service_id())
        weights_list.append(dict(dec.weights))

    svc_stab = stability(top_ids)
    attrs = list(weights_list[0].keys()) if weights_list else []
    w_var = float(np.mean([np.var([w[a] for w in weights_list]) for a in attrs])) if attrs else 0.0
    return StabilityResult(
        service_stability=svc_stab,
        weight_variance=w_var,
        top_service_ids=top_ids,
        weights_list=weights_list,
    )


def run_scalability_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    cascade_controller: CascadeController,
    agent_controller: AgentController,
    pool_sizes: Sequence[int] = (25, 100, 500, 2507),
    n_repeats: int = 3,
    seed: int = 2000,
    task_description: Optional[str] = None,
) -> pd.DataFrame:
    desc = task_description or TASK_PROFILES[0].description
    weights = TASK_LOOKUP_TABLE[TASK_PROFILES[0].key]
    rows: List[dict] = []
    for ps in pool_sizes:
        effective_n = min(int(ps), len(normalized_df))
        replace = int(ps) > len(normalized_df)
        for rep in range(n_repeats):
            pool_df = sample_candidate_pool(normalized_df, n=int(ps), seed=seed + rep, replace=replace)
            pool = CandidatePool(pool_df, attribute_cols)

            t0 = time.perf_counter()
            score_pool(pool, weights, "skyline_then_topsis")
            mcdm_s = time.perf_counter() - t0

            cas_dec = cascade_controller.decide(desc, pool)
            rows.append({
                "pool_size": int(ps),
                "effective_pool_size": effective_n,
                "repeat": rep,
                "condition": "mcdm_only",
                "latency_seconds": mcdm_s,
            })
            rows.append({
                "pool_size": int(ps),
                "effective_pool_size": effective_n,
                "repeat": rep,
                "condition": "cascade",
                "latency_seconds": cas_dec.latency_seconds,
            })
            ag_dec = agent_controller.decide(desc, pool, use_cache=False)
            rows.append({
                "pool_size": int(ps),
                "effective_pool_size": effective_n,
                "repeat": rep,
                "condition": "agent_full",
                "latency_seconds": ag_dec.latency_seconds,
            })
    return pd.DataFrame(rows)


def run_missingness_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    cascade_controller: CascadeController,
    agent_controller: AgentController,
    fractions: Sequence[float] = (0.0, 0.10, 0.25),
    imputation_strategy: str = "column_mean",
    n_pools: int = 5,
    pool_size: int = 20,
    seed: int = 3000,
) -> pd.DataFrame:
    rows: List[dict] = []
    for frac in fractions:
        for pi in range(n_pools):
            clean_df = sample_candidate_pool(normalized_df, n=pool_size, seed=seed + pi)
            if frac > 0.0:
                masked_df = inject_missingness(clean_df, attribute_cols, fraction=float(frac), seed=seed + pi + int(frac * 100))
                imputed_df = impute_missing(masked_df, attribute_cols, strategy=imputation_strategy)
            else:
                imputed_df = clean_df
            pool = CandidatePool(imputed_df, attribute_cols)
            for prof in TASK_PROFILES[:4]:
                ref_w = TASK_LOOKUP_TABLE[prof.key]
                lu_scores = topsis(pool, ref_w)
                lu_r = regret(clean_df, lu_scores, ref_w, attribute_cols)
                rows.append({"missing_fraction": float(frac), "pool_idx": pi, "task_key": prof.key, "condition": "lookup_table", "regret": lu_r})

                cas_dec = cascade_controller.decide(prof.description, pool)
                cas_r = regret(clean_df, cas_dec.ranking, ref_w, attribute_cols)
                rows.append({"missing_fraction": float(frac), "pool_idx": pi, "task_key": prof.key, "condition": "cascade", "regret": cas_r})

                ag_dec = agent_controller.decide(prof.description, pool, use_cache=False)
                ag_r = regret(clean_df, ag_dec.ranking, ref_w, attribute_cols)
                rows.append({"missing_fraction": float(frac), "pool_idx": pi, "task_key": prof.key, "condition": "agent_full", "regret": ag_r})
    return pd.DataFrame(rows)


def run_online_stream_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    cascade_controller: CascadeController,
    n_requests: int = 60,
    rolling_window: int = 10,
    pool_size: int = 20,
    seed: int = 4000,
    input_per_1m_usd: float = 0.40,
    output_per_1m_usd: float = 0.40,
    tier1_per_1k_calls_usd: float = 0.05,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stream_items: List[Tuple[str, str, dict]] = []
    for p in TASK_PROFILES:
        stream_items.append(("seen", p.description, TASK_LOOKUP_TABLE[p.key]))
        for pdesc in PARAPHRASED_TASKS.get(p.key, []):
            stream_items.append(("paraphrased", pdesc, TASK_LOOKUP_TABLE[p.key]))
    for t in HELD_OUT_TASKS:
        stream_items.append(("unseen", t.description, TASK_LOOKUP_TABLE[t.nearest_profile_key]))

    rows: List[dict] = []
    tiers_hist: List[str] = []
    cum_cascade_cost = 0.0
    cum_llm_cost = 0.0
    baseline_call_cost = (1000.0 / 1e6) * input_per_1m_usd + (150.0 / 1e6) * output_per_1m_usd

    for req_i in range(n_requests):
        idx = int(rng.integers(0, len(stream_items)))
        tkind, desc, ref_w = stream_items[idx]
        pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=seed + req_i), attribute_cols)
        dec = cascade_controller.decide(desc, pool)
        r = regret(pool.df, dec.ranking, ref_w, attribute_cols)
        tiers_hist.append(dec.tier)

        win = tiers_hist[-rolling_window:]
        wn = len(win)
        t0_pct = sum(1 for t in win if t == "index") * 100.0 / wn
        t1_pct = sum(1 for t in win if t == "laya") * 100.0 / wn
        t2_pct = sum(1 for t in win if t == "llm") * 100.0 / wn

        req_cost = dollar_cost_per_1k(
            [dec.prompt_tokens],
            [dec.completion_tokens],
            [dec.tier],
            input_per_1m_usd=input_per_1m_usd,
            output_per_1m_usd=output_per_1m_usd,
            tier1_per_1k_calls_usd=tier1_per_1k_calls_usd,
        ) / 1000.0
        cum_cascade_cost += req_cost
        cum_llm_cost += max(baseline_call_cost, req_cost)
        savings_pct = ((cum_llm_cost - cum_cascade_cost) / cum_llm_cost * 100.0) if cum_llm_cost > 0 else 0.0

        rows.append({
            "request_idx": req_i + 1,
            "task_kind": tkind,
            "tier": dec.tier,
            "regret": r,
            "api_calls": dec.api_calls,
            "rolling_t0_pct": t0_pct,
            "rolling_t1_pct": t1_pct,
            "rolling_t2_pct": t2_pct,
            "cumulative_cost_savings_pct": savings_pct,
        })
    return pd.DataFrame(rows)


def run_threshold_grid_protocol(
    normalized_df: pd.DataFrame,
    attribute_cols: Sequence[str],
    agent_controller: AgentController,
    semantic_index_factory: Callable[[], object],
    system1_model: object,
    similarity_thresholds: Sequence[float] = (0.75, 0.80, 0.85, 0.90, 0.95),
    confidence_thresholds: Sequence[float] = (0.50, 0.60, 0.70, 0.80, 0.90),
    n_pools: int = 3,
    pool_size: int = 20,
    seed: int = 6000,
    input_per_1m_usd: float = 0.40,
    output_per_1m_usd: float = 0.40,
    tier1_per_1k_calls_usd: float = 0.05,
) -> pd.DataFrame:
    rows: List[dict] = []
    tasks = [(p.key, p.description, TASK_LOOKUP_TABLE[p.key]) for p in TASK_PROFILES[:4]]
    for sim_t in similarity_thresholds:
        for conf_t in confidence_thresholds:
            idx = semantic_index_factory()
            cas = CascadeController(
                agent_controller=agent_controller,
                semantic_index=idx,  # type: ignore[arg-type]
                system1_model=system1_model,  # type: ignore[arg-type]
                similarity_threshold=float(sim_t),
                confidence_threshold=float(conf_t),
            )
            regs, tiers, p_toks, c_toks = [], [], [], []
            for pass_i in range(2):
                for pi in range(n_pools):
                    pool = CandidatePool(sample_candidate_pool(normalized_df, n=pool_size, seed=seed + pi), attribute_cols)
                    for _, desc, ref_w in tasks:
                        dec = cas.decide(desc, pool)
                        regs.append(regret(pool.df, dec.ranking, ref_w, attribute_cols))
                        tiers.append(dec.tier)
                        p_toks.append(dec.prompt_tokens)
                        c_toks.append(dec.completion_tokens)
            cost_1k = dollar_cost_per_1k(
                p_toks, c_toks, tiers,
                input_per_1m_usd=input_per_1m_usd,
                output_per_1m_usd=output_per_1m_usd,
                tier1_per_1k_calls_usd=tier1_per_1k_calls_usd,
            )
            rows.append({
                "similarity_threshold": float(sim_t),
                "confidence_threshold": float(conf_t),
                "mean_regret": float(np.mean(regs)) if regs else 0.0,
                "escalation_rate": float(sum(t == "llm" for t in tiers) / len(tiers)) if tiers else 0.0,
                "cost_per_1k_usd": cost_1k,
            })
    return pd.DataFrame(rows)


def inject_correlated_missingness(
    pool: CandidatePool,
    col: str,
    frac: float,
    seed: int,
) -> CandidatePool:
    """Drop an entire metric column for a contiguous block of instances (correlated outage)."""
    if col not in pool.df.columns:
        raise KeyError(f"Column {col!r} not in candidate pool")
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"frac must be in [0.0, 1.0], got {frac}")
    out_df = pool.df.copy()
    n = len(out_df)
    if n > 0 and frac > 0.0:
        block_len = min(n, max(1, int(round(frac * n))))
        rng = np.random.default_rng(seed)
        start = int(rng.integers(0, n - block_len + 1))
        col_idx = out_df.columns.get_loc(col)
        out_df.iloc[start : start + block_len, col_idx] = np.nan
    return CandidatePool(
        df=out_df,
        attribute_cols=pool.attribute_cols,
        is_synthetic_data=pool.is_synthetic_data,
    )
