#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from tabulate import tabulate

from _dry_run import DryRunEmbedder, DryRunSystem1
from cascade_qos.analysis.stage_figures import export_no_query_untouched_table
from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from cascade_qos.data.tasks import CLOUD_IAAS_SPLITS, CLOUD_IAAS_TASK_PROFILE_BY_KEY
from cascade_qos.eval.metrics import (
    DEFAULT_LOCKED_NADIR,
    best_per_pool_oracle_utility,
    binary_expected_calibration_error,
    brier_score,
    cliffs_delta,
    composite_regret_profiles,
    compute_regret_vector,
    holm_bonferroni,
    latency_p50_p95_p99,
    ndcg_at_k,
    pareto_hypervolume,
    warm_t0_hit_rate,
    weight_cosine_similarity,
    weight_mae,
)
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.cascade import CascadeController, compute_pool_perception, select_mcdm_strategy
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier0_index import ExactHashIndex, SemanticIndex, SentenceTransformerEmbedder
from cascade_qos.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1
from cascade_qos.tiers.tier1_supervised import NonDecoupledLLMCascade, SupervisedWeightRegressor
from cascade_qos.tiers.backends import MockBackend, build_backend_from_config
from cascade_qos.tiers.reasoners import AgentController, DirectWeightReasoner
from cascade_qos.tiers.tier2_cache import Tier2LLMCache
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool

METHODS_ORDER: Tuple[str, ...] = (
    "agent_full_t2",
    "direct_weight_ood_ablation",
    "supervised_ridge_t1",
    "non_decoupled_llm_cascade",
    "cascade_full_t0_t1_t2",
    "cascade_cost_matched_tau",
    "exact_hash_t0_t1_t2",
    "margin_router_t0_t2",
    "cascade_local_t1_t2",
)


def _t2_cost_usd(in_tok: int, out_tok: int, cfg_pricing: Any, model_name: str) -> float:
    m_price = cfg_pricing.models.get(model_name, {})
    in_rate = float(m_price.get("input_per_1m_usd", cfg_pricing.default_input_per_1m_usd))
    out_rate = float(m_price.get("output_per_1m_usd", cfg_pricing.default_output_per_1m_usd))
    return (in_tok / 1e6) * in_rate + (out_tok / 1e6) * out_rate


def _is_valid_simplex(weights: Dict[str, float], attrs: Tuple[str, ...]) -> bool:
    if set(weights.keys()) != set(attrs):
        return False
    vals = list(weights.values())
    return all(np.isfinite(v) and v >= 0.0 for v in vals) and abs(sum(vals) - 1.0) < 1e-5


def _safe_wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    if len(diff) < 2 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return 1.0 if np.isnan(p) else p
    except ValueError:
        return 1.0


def _calibration_bins(
    pred_acc: np.ndarray,
    emp_acc: np.ndarray,
    n_bins: int = 10,
) -> List[Dict[str, Any]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (pred_acc >= lo) & (pred_acc <= hi if i == n_bins - 1 else pred_acc < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            bins.append(
                {
                    "bin_center": float(0.5 * (lo + hi)),
                    "pred_acc": float(pred_acc[mask].mean()),
                    "emp_acc": float(emp_acc[mask].mean()),
                    "count": cnt,
                }
            )
    return bins


def _parse_csv_arg(raw: Optional[str], default_val: str) -> List[str]:
    if raw is None or not raw.strip():
        return [default_val]
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items if items else [default_val]


def _evaluate_model_pair(
    *,
    cfg: Any,
    args: argparse.Namespace,
    tmp_dir: Path,
    t2_model_name: str,
    emb_model_name: str,
    embedder: Any,
    t1_cloud: Any,
    t2_backend: Any,
    small_backend: Any,
    small_model_name: str,
    t1_cache: Tier1DecisionCache,
    t2_cache: Tier2LLMCache,
    test_pools: Sequence[CandidatePool],
    tasks_list: Sequence[Any],
    base_queries: Sequence[Tuple[str, str, Any]],
    archetypes: Dict[str, Dict[str, Any]],
    seen_archetypes: Dict[str, Dict[str, Any]],
    attrs: Tuple[str, ...],
    tool_menu: Tuple[str, ...],
    s_hash: str,
    tau_t0: float,
    tau_t1: float,
    tau_write: float,
    tau_margin: float,
    tau_cost_matched: float,
    allow_t2_wb: bool,
    n_stream_seeds: int,
    base_seed: int,
    oracle_u_cache: Dict[Tuple[int, str], float],
    ref_series_cache: Dict[Tuple[int, str], pd.Series],
    op_u_cache: Dict[Tuple[int, str, str], float],
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    t1_local = LocalEmbeddingTier1(
        embedder=embedder,
        archetypes=archetypes,
        mode="nearest",
        confidence_signal="margin",
    )
    t1_local.warmup()

    t1_supervised = SupervisedWeightRegressor(
        embedder=embedder,
        train_tasks=CLOUD_IAAS_SPLITS["train"],
        attribute_cols=attrs,
        model_type="ridge",
    )
    t1_supervised.warmup()

    tag = f"{t2_model_name}__{emb_model_name}".replace("/", "_").replace(":", "_")
    t2_ctrl = AgentController(
        backend=t2_backend,
        attribute_cols=attrs,
        memory_path=tmp_dir / f"memory_{tag}.jsonl" if args.dry_run else cfg.cloud_iaas.cloud_iaas_memory_path,
        tool_menu=tool_menu,
        k_memory=cfg.agent.k_memory,
        reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
    )
    t2_direct_ctrl = AgentController(
        backend=t2_backend,
        attribute_cols=attrs,
        memory_path=tmp_dir / f"memory_direct_{tag}.jsonl",
        tool_menu=tool_menu,
        k_memory=cfg.agent.k_memory,
        reasoning_strategy=DirectWeightReasoner(archetypes=None),
    )
    non_decoupled = NonDecoupledLLMCascade(
        small_backend=small_backend,
        large_backend=t2_backend,
        attribute_cols=attrs,
        tool_menu=tool_menu,
        confidence_threshold=tau_t1,
        max_parse_retries=1,
        small_model_name=small_model_name,
        large_model_name=t2_model_name,
        temperature=cfg.llm.temperature,
        use_cache=True,
    )
    t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

    def _ref_series(pool: CandidatePool, pool_seed: int, task: Any) -> pd.Series:
        key = (pool_seed, task.task_key)
        if key not in ref_series_cache:
            ref_vec = pool.df.loc[:, list(attrs)].to_numpy(dtype=float) @ np.array(
                [task.weights[c] for c in attrs], dtype=float
            )
            ref_series_cache[key] = pd.Series(ref_vec, index=pool.df.index)
        return ref_series_cache[key]

    def _oracle_u(pool: CandidatePool, pool_seed: int, task: Any) -> float:
        key = (pool_seed, task.task_key)
        if key not in oracle_u_cache:
            oracle_u_cache[key] = best_per_pool_oracle_utility(pool, task.weights, attrs)
        return oracle_u_cache[key]

    def _operator_u(pool: CandidatePool, pool_seed: int, task: Any, strategy: str, ref_s: pd.Series) -> float:
        key = (pool_seed, task.task_key, strategy)
        if key not in op_u_cache:
            op_scores = score_pool(pool, task.weights, strategy)
            op_top = op_scores.sort_values(ascending=False).index[0]
            op_u_cache[key] = float(ref_s.loc[op_top])
        return op_u_cache[key]

    rows: List[Dict[str, Any]] = []

    def _record(
        method: str,
        pass_kind: str,
        q_kind: str,
        task: Any,
        pool: CandidatePool,
        pool_seed: int,
        stream_seed: int,
        weights: Dict[str, float],
        tier_used: str,
        lat_ms: float,
        c_t1: float,
        c_t2: float,
        fallback_triggered: bool = False,
        *,
        strategy: str = "weighted_sum",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        ranking: Optional[pd.Series] = None,
    ) -> None:
        scores = ranking if ranking is not None else score_pool(pool, weights, strategy)
        ref_s = _ref_series(pool, pool_seed, task)
        oracle_u = _oracle_u(pool, pool_seed, task)
        chosen_top = scores.sort_values(ascending=False).index[0]
        reg = max(0.0, float(oracle_u - ref_s.loc[chosen_top]))
        op_u = _operator_u(pool, pool_seed, task, strategy, ref_s)
        mcdm_op_reg = max(0.0, float(oracle_u - op_u))
        ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
        cos_sim = weight_cosine_similarity(weights, task.weights, attrs)
        mae = float(np.mean(list(weight_mae(weights, task.weights, attrs).values())))
        rows.append(
            {
                "tier2_model": t2_model_name,
                "embedder_model": emb_model_name,
                "method": method,
                "pass_kind": pass_kind,
                "query_kind": q_kind,
                "difficulty": task.tier,
                "is_ood": bool(task.is_ood),
                "family_id": str(task.family_id or task.task_key),
                "task_key": task.task_key,
                "pool_seed": pool_seed,
                "stream_seed": stream_seed,
                "tier_used": tier_used,
                "strategy": strategy,
                "prompt_tokens": int(prompt_tokens),
                "completion_tokens": int(completion_tokens),
                "oracle_utility": float(oracle_u),
                "mcdm_operator_regret": float(mcdm_op_reg),
                "regret": reg,
                "top1_hit": int(reg <= 1e-9),
                "ndcg@5": ndcg5,
                "w_cos_sim": cos_sim,
                "w_mae": mae,
                "latency_ms": lat_ms,
                "t1_cost_usd": c_t1,
                "t2_cost_usd": c_t2,
                "total_cost_usd": c_t1 + c_t2,
                "write_back_poison": int(tier_used == "index" and reg > 0.01),
                "fallback_triggered": int(fallback_triggered),
                "valid_weights": bool(_is_valid_simplex(weights, attrs)),
                "is_synthetic_data": False,
            }
        )

    def _record_cascade_dec(
        method: str,
        pass_kind: str,
        q_kind: str,
        task: Any,
        pool: CandidatePool,
        pool_seed: int,
        stream_seed: int,
        dec: Any,
        has_t1_cost: bool,
    ) -> None:
        c_t1 = t1_unit_cost if (has_t1_cost and dec.tier != "index") else 0.0
        c_t2 = (
            _t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg.pricing, t2_model_name)
            if dec.tier == "llm"
            else 0.0
        )
        _record(
            method,
            pass_kind,
            q_kind,
            task,
            pool,
            pool_seed,
            stream_seed,
            dec.weights,
            dec.tier,
            dec.latency_seconds * 1000.0,
            c_t1,
            c_t2,
            dec.fallback_triggered,
            strategy=dec.strategy,
            prompt_tokens=dec.prompt_tokens,
            completion_tokens=dec.completion_tokens,
            ranking=dec.ranking,
        )

    for s_idx in range(n_stream_seeds):
        stream_seed = base_seed + 1000 + s_idx
        rng = np.random.default_rng(stream_seed)
        order = rng.permutation(len(base_queries))
        shuffled_stream = [base_queries[int(i)] for i in order]

        idx_cloud = SemanticIndex(tmp_dir / f"cloud_{tag}_{stream_seed}.db", embedder)
        idx_exact = ExactHashIndex()
        idx_margin = SemanticIndex(tmp_dir / f"margin_{tag}_{stream_seed}.db", embedder)
        idx_local = SemanticIndex(tmp_dir / f"local_{tag}_{stream_seed}.db", embedder)
        idx_cost_matched = SemanticIndex(tmp_dir / f"cm_{tag}_{stream_seed}.db", embedder)

        ctrl_cloud = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_cloud,
            system1_model=t1_cloud,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_write,
            allow_tier2_write_back=allow_t2_wb,
        )
        ctrl_exact = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_exact,
            system1_model=t1_cloud,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_write,
            allow_tier2_write_back=allow_t2_wb,
        )
        ctrl_local = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_local,
            system1_model=t1_local,
            similarity_threshold=tau_t0,
            confidence_threshold=args.local_margin_threshold,
            write_back_tier1=True,
            write_back_confidence_threshold=args.local_margin_threshold,
            allow_tier2_write_back=allow_t2_wb,
        )
        ctrl_margin = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_margin,
            system1_model=t1_local,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_margin,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_margin,
            allow_tier2_write_back=allow_t2_wb,
        )
        ctrl_cost_matched = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_cost_matched,
            system1_model=t1_cloud,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_cost_matched,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_write,
            allow_tier2_write_back=allow_t2_wb,
        )

        seen_tasks: set[str] = set()

        for q_idx, (q_kind, q_text, task) in enumerate(shuffled_stream):
            p_idx = (s_idx + q_idx) % len(test_pools)
            pool = test_pools[p_idx]
            pool_seed = base_seed + 10 + p_idx
            pass_kind = "warm" if task.task_key in seen_tasks else "cold"
            seen_tasks.add(task.task_key)

            # 1. agent_full_t2 (convex archetype blending)
            p2 = t2_cache.predict(
                t2_ctrl, q_text, pool, cfg.llm.provider, t2_model_name,
                "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override=None,
            )
            c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, t2_model_name)
            t_s = time.perf_counter()
            r2 = score_pool(pool, p2.weights, p2.strategy)
            s_ms = (time.perf_counter() - t_s) * 1000.0
            _record(
                "agent_full_t2", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                p2.weights, "llm", p2.latency_ms + s_ms, 0.0, c2, p2.fallback_triggered,
                strategy=p2.strategy, prompt_tokens=p2.input_tokens, completion_tokens=p2.output_tokens, ranking=r2,
            )

            # 2. Direct-regression OOD ablation (no archetypes)
            p2_dir = t2_cache.predict(
                t2_direct_ctrl, q_text, pool, cfg.llm.provider, t2_model_name,
                "DirectWeightReasoner_NoArchetypes", s_hash, cfg.llm.temperature, strategy_override=None,
            )
            c2_dir = _t2_cost_usd(p2_dir.input_tokens, p2_dir.output_tokens, cfg.pricing, t2_model_name)
            t_s_dir = time.perf_counter()
            r2_dir = score_pool(pool, p2_dir.weights, p2_dir.strategy)
            s_ms_dir = (time.perf_counter() - t_s_dir) * 1000.0
            _record(
                "direct_weight_ood_ablation", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                p2_dir.weights, "llm", p2_dir.latency_ms + s_ms_dir, 0.0, c2_dir, p2_dir.fallback_triggered,
                strategy=p2_dir.strategy, prompt_tokens=p2_dir.input_tokens, completion_tokens=p2_dir.output_tokens, ranking=r2_dir,
            )

            # 3. SupervisedWeightRegressor (Ridge on Train embeddings)
            t_sup = time.perf_counter()
            w_sup, _ = t1_supervised.predict(q_text)
            sup_strat = t1_supervised.default_strategy
            r_sup = score_pool(pool, w_sup, sup_strat)
            sup_ms = (time.perf_counter() - t_sup) * 1000.0
            _record(
                "supervised_ridge_t1", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                w_sup, "tier1_supervised", sup_ms, 0.0, 0.0, False,
                strategy=sup_strat, prompt_tokens=0, completion_tokens=0, ranking=r_sup,
            )

            # 4. NonDecoupledLLMCascade (small -> large LLM)
            nd_res = non_decoupled.decide(q_text, pool, strategy_override=None)
            c_nd = (
                _t2_cost_usd(nd_res.small_prompt_tokens, nd_res.small_completion_tokens, cfg.pricing, small_model_name)
                + _t2_cost_usd(nd_res.large_prompt_tokens, nd_res.large_completion_tokens, cfg.pricing, t2_model_name)
            )
            _record(
                "non_decoupled_llm_cascade", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                nd_res.weights, nd_res.tier, nd_res.latency_seconds * 1000.0, 0.0, c_nd, nd_res.fallback_triggered,
                strategy=nd_res.strategy, prompt_tokens=nd_res.prompt_tokens, completion_tokens=nd_res.completion_tokens, ranking=nd_res.ranking,
            )

            # 5. Cascade variants (route MCDM operator via select_mcdm_strategy)
            for m_name, ctrl_m, t1_c, t1_lbl, has_t1_c in (
                ("cascade_full_t0_t1_t2", ctrl_cloud, t1_cache, "decision", True),
                ("exact_hash_t0_t1_t2", ctrl_exact, t1_cache, "decision", True),
                ("cascade_local_t1_t2", ctrl_local, None, "local_embed", False),
                ("margin_router_t0_t2", ctrl_margin, None, "local_embed", False),
                ("cascade_cost_matched_tau", ctrl_cost_matched, t1_cache, "decision", True),
            ):
                dec = ctrl_m.decide_with_caches(
                    q_text,
                    pool,
                    t1_cache=t1_c,
                    t2_cache=t2_cache,
                    strategy_override=None,
                    schema_hash_str=s_hash,
                    llm_provider=cfg.llm.provider,
                    llm_model=t2_model_name,
                    reasoner_mode="DirectWeightReasoner",
                    llm_temperature=cfg.llm.temperature,
                    tier1_label=t1_lbl,
                    allow_write_back=True,
                )
                _record_cascade_dec(m_name, pass_kind, q_kind, task, pool, pool_seed, stream_seed, dec, has_t1_c)

    return pd.DataFrame(rows), {"t2_ctrl": t2_ctrl}


def _summarize_df_metrics(
    df: pd.DataFrame,
    methods: Sequence[str],
) -> Tuple[
    Dict[str, float],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, int]],
    Dict[str, Any],
]:
    hv_summary: Dict[str, float] = {}
    regret_vec_summary: Dict[str, Dict[str, float]] = {}
    composite_profiles_summary: Dict[str, Dict[str, float]] = {}
    latency_stats: Dict[str, Dict[str, float]] = {}
    token_summary: Dict[str, Dict[str, float]] = {}
    strategy_counts: Dict[str, Dict[str, int]] = {}

    sla_cost_cap = float(DEFAULT_LOCKED_NADIR[1])
    sla_lat_cap = float(DEFAULT_LOCKED_NADIR[2])
    eligible_sla: List[Dict[str, Any]] = []

    for method in methods:
        method_df = df[df["method"] == method]
        if len(method_df) == 0:
            continue
        p50_ms, p95_ms, p99_ms = latency_p50_p95_p99(method_df["latency_ms"])
        mean_reg = float(method_df["regret"].mean())
        cost_1k = float(method_df["total_cost_usd"].mean() * 1000.0)
        mean_op_reg = float(method_df["mcdm_operator_regret"].mean()) if "mcdm_operator_regret" in method_df.columns else 0.0

        pts = np.array([[mean_reg, cost_1k, float(p95_ms)]])
        hv_summary[method] = pareto_hypervolume(pts, nadir=DEFAULT_LOCKED_NADIR)
        rvec = compute_regret_vector(
            quality_regret=mean_reg,
            cost_usd_per_1k=cost_1k,
            oracle_cost_usd_per_1k=0.0,
            latency_ms=float(p95_ms),
            sla_latency_ms=sla_lat_cap,
            escalation_regret=float((method_df["tier_used"].isin(["llm", "large_llm"])).mean()),
            cache_poison_regret=float(method_df["write_back_poison"].mean()),
            mcdm_operator_regret=mean_op_reg,
        )
        regret_vec_summary[method] = rvec
        composite_profiles_summary[method] = composite_regret_profiles(rvec)
        latency_stats[method] = {"p50_ms": float(p50_ms), "p95_ms": float(p95_ms), "p99_ms": float(p99_ms)}
        in_tot = int(method_df["prompt_tokens"].sum()) if "prompt_tokens" in method_df.columns else 0
        out_tot = int(method_df["completion_tokens"].sum()) if "completion_tokens" in method_df.columns else 0
        n_q = len(method_df)
        token_summary[method] = {
            "prompt_tokens_total": float(in_tot),
            "completion_tokens_total": float(out_tot),
            "mean_prompt_tokens": float(in_tot / n_q) if n_q else 0.0,
            "mean_completion_tokens": float(out_tot / n_q) if n_q else 0.0,
        }
        if "strategy" in method_df.columns:
            strategy_counts[method] = {str(k): int(v) for k, v in method_df["strategy"].value_counts().to_dict().items()}
        if cost_1k <= sla_cost_cap and float(p95_ms) <= sla_lat_cap:
            eligible_sla.append(
                {
                    "method": method,
                    "mean_regret": mean_reg,
                    "cost_per_1k_usd": cost_1k,
                    "p95_ms": float(p95_ms),
                }
            )

    best_sla = min(eligible_sla, key=lambda r: r["mean_regret"]) if eligible_sla else None
    sla_summary: Dict[str, Any] = {
        "cost_cap_usd_per_1k": sla_cost_cap,
        "latency_p95_cap_ms": sla_lat_cap,
        "best_method": best_sla["method"] if best_sla else None,
        "min_regret": best_sla["mean_regret"] if best_sla else None,
        "eligible_methods": eligible_sla,
    }
    return (
        hv_summary,
        regret_vec_summary,
        composite_profiles_summary,
        latency_stats,
        token_summary,
        strategy_counts,
        sla_summary,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Held-Out Test Evaluation (CLOUD_IAAS_SPLITS['test']).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--n-stream-seeds", type=int, default=5)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--tables-dir", type=str, default="results/tables/paper")
    parser.add_argument("--locked-params", default="results/runs/stage4_locked_params.json")
    parser.add_argument("--t1-cache", default="results/cache/tier1_decision_cache.jsonl")
    parser.add_argument("--t2-cache", default="results/cache/tier2_llm_cache.jsonl")
    parser.add_argument("--local-margin-threshold", type=float, default=0.12)
    parser.add_argument("--small-model", type=str, default=None)
    parser.add_argument("--tier2-models", type=str, default=None, help="Comma-separated Tier 2 LLM models to sweep.")
    parser.add_argument("--embedder-models", type=str, default=None, help="Comma-separated Tier 0 embedders to sweep.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    locked = json.loads(Path(args.locked_params).read_text(encoding="utf-8"))
    tau_t0 = float(locked["tau_t0_star"])
    tau_t1 = float(locked["tau_t1_star"])
    tau_write = float(locked.get("tau_write_star", cfg.cascade.write_back_confidence_threshold))
    tau_margin = float(locked.get("tau_margin_star", args.local_margin_threshold))
    tau_cost_matched = float(locked.get("tau_t1_cost_matched", max(0.35, tau_t1 - 0.10)))
    allow_t2_wb = False  # ADR-003: never write Tier 2 decisions back to Tier 0 in Stage 4

    tier2_models = _parse_csv_arg(args.tier2_models, cfg.llm.model)
    embedder_models = _parse_csv_arg(args.embedder_models, cfg.cascade.embedder_model)

    base_seed = cfg.cloud_iaas.seed
    pool_size = cfg.cloud_iaas.pool_size
    n_pools = args.n_pools if args.n_pools is not None else (2 if args.dry_run else 20)
    n_stream_seeds = max(1, int(args.n_stream_seeds))

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 4 test on synthetic data")

    test_pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(10, 10 + n_pools)
    ]

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = tuple(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)
    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}

    for strat in ("weighted_sum", "topsis", "skyline_then_topsis"):
        score_pool(test_pools[0], {c: 1.0 / len(attrs) for c in attrs}, strat)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        all_test_tasks = CLOUD_IAAS_SPLITS["test"]
        if args.dry_run:
            in_dist_sample = [t for t in all_test_tasks if not t.is_ood][:2]
            ood_sample = [t for t in all_test_tasks if t.is_ood][:2]
            tasks_list = in_dist_sample + ood_sample
            t1_cloud: Any = DryRunSystem1(confidence=0.75)
            t1_cloud.model_id = "dry_run_t1"
            t1_cloud.mode = "choice"
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
            t2_cache = Tier2LLMCache(tmp_dir / "t2_cache.jsonl")
        else:
            tasks_list = all_test_tasks
            t1_cloud = GeminiDecisionModel(
                model_id=cfg.cascade.gemini_decision_model,
                api_version=cfg.cascade.gemini_decision_api_version,
                api_key_env=cfg.cascade.gemini_decision_api_key_env,
                mode="choice",
                confidence_agg="mean",
                qos_archetypes=archetypes,
                rate_limiter=RateLimiter(cfg.rate_limit.tier1_min_interval_s),
                max_retries=cfg.rate_limit.max_retries,
                backoff_base_s=cfg.rate_limit.backoff_base_s,
                backoff_max_s=cfg.rate_limit.backoff_max_s,
            )
            t1_cache = Tier1DecisionCache(args.t1_cache)
            t2_cache = Tier2LLMCache(args.t2_cache)

        base_queries: List[Tuple[str, str, Any]] = []
        for task in tasks_list:
            base_queries.append(("exact", task.description, task))
            for p_text in task.paraphrases:
                base_queries.append(("paraphrased", p_text, task))

        embedder_cache: Dict[str, Any] = {}
        backend_cache: Dict[str, Any] = {}

        def _get_embedder(emb_name: str) -> Any:
            if emb_name not in embedder_cache:
                if args.dry_run:
                    embedder_cache[emb_name] = DryRunEmbedder()
                else:
                    emb = SentenceTransformerEmbedder(emb_name)
                    emb.warmup()
                    embedder_cache[emb_name] = emb
            return embedder_cache[emb_name]

        def _get_backend(model_name: str) -> Any:
            if model_name not in backend_cache:
                if args.dry_run:
                    w_eq = {c: 1.0 / len(attrs) for c in attrs}
                    backend_cache[model_name] = MockBackend(
                        fixed_response=json.dumps(
                            {"weights": w_eq, "strategy": "weighted_sum", "justification": f"dry_run:{model_name}"}
                        )
                    )
                else:
                    m_cfg = cfg.llm if model_name == cfg.llm.model else dataclasses.replace(cfg.llm, model=model_name)
                    backend_cache[model_name] = build_backend_from_config(m_cfg, rate_limit=cfg.rate_limit)
            return backend_cache[model_name]

        small_model_name = args.small_model or cfg.llm.model
        if args.dry_run:
            w_eq = {c: 1.0 / len(attrs) for c in attrs}
            small_backend: Any = MockBackend(
                fixed_response=json.dumps(
                    {"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run_small", "confidence": 0.65}
                )
            )
        else:
            small_cfg = cfg.llm if small_model_name == cfg.llm.model else dataclasses.replace(cfg.llm, model=small_model_name)
            small_backend = build_backend_from_config(small_cfg, rate_limit=cfg.rate_limit)

        oracle_u_cache: Dict[Tuple[int, str], float] = {}
        ref_series_cache: Dict[Tuple[int, str], pd.Series] = {}
        op_u_cache: Dict[Tuple[int, str, str], float] = {}

        primary_t2 = tier2_models[0]
        primary_emb = embedder_models[0]
        primary_df: Optional[pd.DataFrame] = None
        primary_t2_ctrl: Any = None
        sweep_rows: List[Dict[str, Any]] = []

        for t2_m in tier2_models:
            for emb_m in embedder_models:
                emb_obj = _get_embedder(emb_m)
                t2_be = _get_backend(t2_m)
                pair_df, pair_ctx = _evaluate_model_pair(
                    cfg=cfg,
                    args=args,
                    tmp_dir=tmp_dir,
                    t2_model_name=t2_m,
                    emb_model_name=emb_m,
                    embedder=emb_obj,
                    t1_cloud=t1_cloud,
                    t2_backend=t2_be,
                    small_backend=small_backend,
                    small_model_name=small_model_name,
                    t1_cache=t1_cache,
                    t2_cache=t2_cache,
                    test_pools=test_pools,
                    tasks_list=tasks_list,
                    base_queries=base_queries,
                    archetypes=archetypes,
                    seen_archetypes=seen_archetypes,
                    attrs=attrs,
                    tool_menu=tool_menu,
                    s_hash=s_hash,
                    tau_t0=tau_t0,
                    tau_t1=tau_t1,
                    tau_write=tau_write,
                    tau_margin=tau_margin,
                    tau_cost_matched=tau_cost_matched,
                    allow_t2_wb=allow_t2_wb,
                    n_stream_seeds=n_stream_seeds,
                    base_seed=base_seed,
                    oracle_u_cache=oracle_u_cache,
                    ref_series_cache=ref_series_cache,
                    op_u_cache=op_u_cache,
                )
                if t2_m == primary_t2 and emb_m == primary_emb:
                    primary_df = pair_df
                    primary_t2_ctrl = pair_ctx["t2_ctrl"]

                pair_hv, _, _, pair_lat, pair_tok, _, _ = _summarize_df_metrics(pair_df, METHODS_ORDER)
                for m_name in METHODS_ORDER:
                    sub_m = pair_df[pair_df["method"] == m_name]
                    if len(sub_m) == 0:
                        continue
                    sweep_rows.append(
                        {
                            "tier2_model": t2_m,
                            "embedder_model": emb_m,
                            "method": m_name,
                            "n_queries": int(len(sub_m)),
                            "mean_regret": float(sub_m["regret"].mean()),
                            "top1_hit_rate": float(sub_m["top1_hit"].mean()),
                            "warm_t0_hit_rate": warm_t0_hit_rate(sub_m["tier_used"].tolist(), sub_m["pass_kind"].tolist()),
                            "t2_esc_rate": float(sub_m["tier_used"].isin(["llm", "large_llm"]).mean()),
                            "p50_ms": pair_lat[m_name]["p50_ms"],
                            "p95_ms": pair_lat[m_name]["p95_ms"],
                            "p99_ms": pair_lat[m_name]["p99_ms"],
                            "cost_per_1k_usd": float(sub_m["total_cost_usd"].mean() * 1000.0),
                            "pareto_hypervolume": float(pair_hv[m_name]),
                            "prompt_tokens_total": int(pair_tok[m_name]["prompt_tokens_total"]),
                            "completion_tokens_total": int(pair_tok[m_name]["completion_tokens_total"]),
                            "is_synthetic_data": False,
                        }
                    )

        assert primary_df is not None and primary_t2_ctrl is not None
        df = primary_df
        embedder = _get_embedder(primary_emb)
        t2_ctrl = primary_t2_ctrl
        t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = runs_dir / "stage4_cloud_iaas_test.csv"
        df.to_csv(out_path, index=False)

        sweep_out = runs_dir / "stage4_model_sweep.csv"
        pd.DataFrame(sweep_rows).to_csv(sweep_out, index=False)

        (
            hv_summary,
            regret_vec_summary,
            composite_profiles_summary,
            latency_stats,
            token_summary,
            strategy_counts,
            sla_summary,
        ) = _summarize_df_metrics(df, METHODS_ORDER)

        print(f"\n=== Stage 4 Test Split ({n_stream_seeds} stream seeds, tau_T0*={tau_t0}, tau_T1*={tau_t1}, tau_cm={tau_cost_matched}) ===")
        pw_rows = []
        for method in METHODS_ORDER:
            method_df = df[df["method"] == method]
            for pk in ("cold", "warm"):
                sub = method_df[method_df["pass_kind"] == pk]
                if len(sub) == 0:
                    continue
                hits = sub[sub["tier_used"] == "index"]
                poison = float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0
                t0_hit_pct = float((sub["tier_used"] == "index").mean() * 100.0)
                p50_s, p95_s, p99_s = latency_p50_p95_p99(sub["latency_ms"])
                pw_rows.append([
                    method, pk, len(sub),
                    f"{t0_hit_pct:.1f}%",
                    f"{(sub['tier_used'].isin(['llm', 'large_llm'])).mean() * 100.0:.1f}%",
                    f"{p50_s:.1f}",
                    f"{p95_s:.1f}",
                    f"{p99_s:.1f}",
                    f"${sub['total_cost_usd'].mean() * 1000.0:.4f}",
                    f"{sub['regret'].mean():.4f}",
                    f"{poison:.2f}%",
                ])
        print(tabulate(pw_rows, headers=["method", "pass", "n", "t0_hit%", "t2_esc%", "p50_ms", "p95_ms", "p99_ms", "cost_per_1k", "regret", "poison%"], tablefmt="github"))

        # Family-clustered Wilcoxon + Holm-Bonferroni + Cliff's delta vs cascade_full_t0_t1_t2
        ours_fam = df[df["method"] == "cascade_full_t0_t1_t2"].groupby("family_id")["regret"].mean()
        baselines = [m for m in METHODS_ORDER if m != "cascade_full_t0_t1_t2"]
        raw_ps: List[float] = []
        sig_records: Dict[str, Dict[str, float]] = {}
        for bm in baselines:
            bm_fam = df[df["method"] == bm].groupby("family_id")["regret"].mean()
            common = ours_fam.index.intersection(bm_fam.index)
            x_v = ours_fam.loc[common].to_numpy(dtype=float)
            y_v = bm_fam.loc[common].to_numpy(dtype=float)
            p_raw = _safe_wilcoxon_p(x_v, y_v)
            raw_ps.append(p_raw)
            sig_records[bm] = {
                "n_families": int(len(common)),
                "p_raw": p_raw,
                "cliffs_delta": cliffs_delta(x_v, y_v),
            }
        adj_ps = holm_bonferroni(raw_ps)
        for bm, p_adj in zip(baselines, adj_ps):
            sig_records[bm]["p_holm"] = float(p_adj)

        fb_summary: Dict[str, Any] = {}
        for m in METHODS_ORDER:
            sub_m = df[df["method"] == m]
            fb_summary[m] = {
                "n_queries": int(len(sub_m)),
                "n_fallbacks": int(sub_m["fallback_triggered"].sum()),
                "fallback_rate": float(sub_m["fallback_triggered"].mean()) if len(sub_m) else 0.0,
            }

        summary_payload = {
            "n_stream_seeds": n_stream_seeds,
            "tier2_models_swept": tier2_models,
            "embedder_models_swept": embedder_models,
            "locked_nadir": list(DEFAULT_LOCKED_NADIR),
            "pareto_hypervolume": hv_summary,
            "regret_vectors": regret_vec_summary,
            "composite_regret_profiles": composite_profiles_summary,
            "latency_stats": latency_stats,
            "token_summary": token_summary,
            "mcdm_strategy_counts": strategy_counts,
            "sla_constrained_min_regret": sla_summary,
            "family_clustered_significance": sig_records,
            "fallback_summary": fb_summary,
            "model_sweep": sweep_rows,
        }
        summary_out = runs_dir / "stage4_summary.json"
        summary_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        # Export No Query Left Untouched table (strictly separating ID Cold/Warm from OOD Hard)
        is_ood_mask = df["is_ood"].astype(bool) if "is_ood" in df.columns else pd.Series(False, index=df.index)
        regimes: Dict[str, pd.DataFrame] = {
            "Stable (Cold)": df[(df["pass_kind"] == "cold") & (~is_ood_mask)],
            "Stable (Warm)": df[(df["pass_kind"] == "warm") & (~is_ood_mask)],
            "OOD Hard": df[is_ood_mask],
        }
        t_out_dir = runs_dir if args.dry_run else Path(args.tables_dir)
        export_no_query_untouched_table(regimes, t_out_dir)

        iso_x = np.asarray(locked.get("iso_x_thresholds", []), dtype=float)
        iso_y = np.asarray(locked.get("iso_y_thresholds", []), dtype=float)
        if len(iso_x) >= 1 and len(iso_x) == len(iso_y):
            test_confs: List[float] = []
            test_errs: List[float] = []
            pool_perceptions = [compute_pool_perception(p) for p in test_pools]
            for p_idx, pool in enumerate(test_pools):
                perc = pool_perceptions[p_idx]
                for _, q_text, task in base_queries:
                    p1_cal = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                    strat_cal = select_mcdm_strategy(p1_cal.strategy, perc)
                    sc_cal = score_pool(pool, p1_cal.weights, strat_cal)
                    oracle_u_cal = oracle_u_cache.get((base_seed + 10 + p_idx, task.task_key))
                    if oracle_u_cal is None:
                        oracle_u_cal = best_per_pool_oracle_utility(pool, task.weights, attrs)
                        oracle_u_cache[(base_seed + 10 + p_idx, task.task_key)] = oracle_u_cal
                    ref_s_cal = ref_series_cache.get((base_seed + 10 + p_idx, task.task_key))
                    if ref_s_cal is None:
                        ref_vec = pool.df.loc[:, list(attrs)].to_numpy(dtype=float) @ np.array(
                            [task.weights[c] for c in attrs], dtype=float
                        )
                        ref_s_cal = pd.Series(ref_vec, index=pool.df.index)
                        ref_series_cache[(base_seed + 10 + p_idx, task.task_key)] = ref_s_cal
                    top_cal = sc_cal.sort_values(ascending=False).index[0]
                    reg_cal = max(0.0, float(oracle_u_cal - ref_s_cal.loc[top_cal]))
                    test_confs.append(float(p1_cal.confidence))
                    test_errs.append(1.0 if reg_cal > 1e-9 else 0.0)
            confs_arr = np.asarray(test_confs, dtype=float)
            errs_arr = np.asarray(test_errs, dtype=float)
            p_err_pre = np.clip(1.0 - confs_arr, 0.0, 1.0)
            p_err_post = np.clip(np.interp(confs_arr, iso_x, iso_y), 0.0, 1.0)
            heldout_cal = {
                "n_obs": len(confs_arr),
                "pre_ece": binary_expected_calibration_error(p_err_pre, errs_arr),
                "post_ece": binary_expected_calibration_error(p_err_post, errs_arr),
                "pre_brier": brier_score(p_err_pre, errs_arr),
                "post_brier": brier_score(p_err_post, errs_arr),
                "pre_bins": _calibration_bins(1.0 - p_err_pre, 1.0 - errs_arr),
                "post_bins": _calibration_bins(1.0 - p_err_post, 1.0 - errs_arr),
            }
            (runs_dir / "stage4_heldout_calibration.json").write_text(json.dumps(heldout_cal, indent=2), encoding="utf-8")

        # Paraphrase ablation CSV (kept for stage_figures compatibility)
        para_rows: List[Dict[str, Any]] = []
        idx_c_para = SemanticIndex(tmp_dir / "para_cloud.db", embedder)
        idx_e_para = ExactHashIndex()
        ctrl_c_para = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_c_para,
            system1_model=t1_cloud,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_write,
            allow_tier2_write_back=allow_t2_wb,
        )
        ctrl_e_para = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_e_para,
            system1_model=t1_cloud,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_write,
            allow_tier2_write_back=allow_t2_wb,
        )
        for task in tasks_list:
            for ctrl_p in (ctrl_c_para, ctrl_e_para):
                ctrl_p.decide_with_caches(
                    task.description,
                    test_pools[0],
                    t1_cache=t1_cache,
                    t2_cache=t2_cache,
                    strategy_override=None,
                    schema_hash_str=s_hash,
                    llm_provider=cfg.llm.provider,
                    llm_model=primary_t2,
                    reasoner_mode="DirectWeightReasoner",
                    llm_temperature=cfg.llm.temperature,
                    tier1_label="decision",
                    allow_write_back=True,
                )
        para_queries = [(qk, qt, t) for qk, qt, t in base_queries if qk == "paraphrased"]
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for q_kind, q_text, task in para_queries:
                ref_s_p = ref_series_cache.get((pool_seed, task.task_key))
                if ref_s_p is None:
                    ref_vec = pool.df.loc[:, list(attrs)].to_numpy(dtype=float) @ np.array(
                        [task.weights[c] for c in attrs], dtype=float
                    )
                    ref_s_p = pd.Series(ref_vec, index=pool.df.index)
                    ref_series_cache[(pool_seed, task.task_key)] = ref_s_p
                oracle_u_p = oracle_u_cache.get((pool_seed, task.task_key))
                if oracle_u_p is None:
                    oracle_u_p = best_per_pool_oracle_utility(pool, task.weights, attrs)
                    oracle_u_cache[(pool_seed, task.task_key)] = oracle_u_p
                for method_name, ctrl_p in (("cascade_full_t0_t1_t2", ctrl_c_para), ("exact_hash_t0_t1_t2", ctrl_e_para)):
                    dec_p = ctrl_p.decide_with_caches(
                        q_text,
                        pool,
                        t1_cache=t1_cache,
                        t2_cache=t2_cache,
                        strategy_override=None,
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=primary_t2,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label="decision",
                        allow_write_back=False,
                    )
                    ct1 = t1_unit_cost if dec_p.tier != "index" else 0.0
                    ct2 = (
                        _t2_cost_usd(dec_p.prompt_tokens, dec_p.completion_tokens, cfg.pricing, primary_t2)
                        if dec_p.tier == "llm"
                        else 0.0
                    )
                    chosen_p = dec_p.ranking.sort_values(ascending=False).index[0]
                    reg_p = max(0.0, float(oracle_u_p - ref_s_p.loc[chosen_p]))
                    para_rows.append(
                        {
                            "method": method_name,
                            "pass_kind": "warm",
                            "query_kind": q_kind,
                            "difficulty": task.tier,
                            "is_ood": bool(task.is_ood),
                            "family_id": str(task.family_id or task.task_key),
                            "task_key": task.task_key,
                            "pool_seed": pool_seed,
                            "tier_used": dec_p.tier,
                            "strategy": dec_p.strategy,
                            "prompt_tokens": int(dec_p.prompt_tokens),
                            "completion_tokens": int(dec_p.completion_tokens),
                            "regret": reg_p,
                            "top1_hit": int(reg_p <= 1e-9),
                            "ndcg@5": ndcg_at_k(pool.df, dec_p.ranking, task.weights, attrs, k=5),
                            "w_cos_sim": weight_cosine_similarity(dec_p.weights, task.weights, attrs),
                            "w_mae": float(np.mean(list(weight_mae(dec_p.weights, task.weights, attrs).values()))),
                            "latency_ms": dec_p.latency_seconds * 1000.0,
                            "t1_cost_usd": ct1,
                            "t2_cost_usd": ct2,
                            "total_cost_usd": ct1 + ct2,
                            "write_back_poison": int(dec_p.tier == "index" and reg_p > 0.01),
                            "fallback_triggered": int(dec_p.fallback_triggered),
                            "valid_weights": bool(_is_valid_simplex(dec_p.weights, attrs)),
                            "is_synthetic_data": False,
                        }
                    )
        para_df = pd.DataFrame(para_rows)
        para_out = runs_dir / "stage4_cloud_iaas_paraphrase_ablation.csv"
        para_df.to_csv(para_out, index=False)
        print(f"\nSaved: {out_path}, {sweep_out}, {summary_out}, {para_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
