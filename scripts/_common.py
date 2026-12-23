from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from scripts.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from scripts.data.tasks import CLOUD_IAAS_SPLITS
from scripts.eval.metrics import (
    DEFAULT_LOCKED_NADIR,
    best_per_pool_oracle_utility,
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
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.cascade import CascadeController
from scripts.tiers.rate_limit import RateLimiter
from scripts.tiers.reasoners import AgentController, DirectWeightReasoner
from scripts.tiers.tier0_index import ExactHashIndex, SemanticIndex
from scripts.tiers.tier1_cache import Tier1DecisionCache
from scripts.tiers.tier1_gemini_decision import GeminiDecisionModel
from scripts.tiers.tier1_local_embed import LocalEmbeddingTier1
from scripts.tiers.tier1_supervised import NonDecoupledLLMCascade, SupervisedWeightRegressor
from scripts.tiers.tier2_cache import Tier2LLMCache
from scripts.types import CandidatePool


def t2_cost_usd(in_tok: int, out_tok: int, cfg_pricing: Any, model_name: str) -> float:
    m_price = cfg_pricing.models.get(model_name, {})
    in_rate = float(m_price.get("input_per_1m_usd", cfg_pricing.default_input_per_1m_usd))
    out_rate = float(m_price.get("output_per_1m_usd", cfg_pricing.default_output_per_1m_usd))
    return (in_tok / 1e6) * in_rate + (out_tok / 1e6) * out_rate


def decision_cost_per_1k(dec: Any, cfg_pricing: Any, model_name: str) -> float:
    if dec.tier == "index":
        return 0.0
    if dec.tier in ("decision", "local_embed", "laya"):
        return float(cfg_pricing.tier1_per_1k_calls_usd)
    return t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg_pricing, model_name) * 1000.0


def load_validated_cloud_iaas_pools(
    data_dir: Path | str,
    *,
    pool_size: int,
    base_seed: int,
    n_pools: int,
    seed_offset: int = 0,
    caller_name: str = "Stage 4",
) -> Tuple[pd.DataFrame, List[CandidatePool]]:
    norm_df, is_synth = load_cloud_iaas_normalized(data_dir)
    if is_synth:
        raise RuntimeError(f"Refusing to run {caller_name} on synthetic data")
    pools = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i)
        for i in range(seed_offset, seed_offset + n_pools)
    ]
    return norm_df, pools


def build_t1_cloud_model(cfg: Any, archetypes: Dict[str, Dict[str, Any]]) -> Any:
    backend = str(getattr(cfg.cascade, "tier1_backend", "gemini_decision")).lower()
    if backend == "laya":
        from scripts.tiers.tier1_laya import LayaDecisionModel

        return LayaDecisionModel(
            model_id=cfg.cascade.laya_model_id,
            confidence_agg=cfg.cascade.confidence_agg,
        )
    if backend in ("openai_compat", "nvidia_nim", "groq", "openai", "ollama"):
        from scripts.tiers.tier1_gemini_decision import OpenAIDecisionModel

        prov = cfg.cascade.tier1_provider if backend == "openai_compat" else backend
        return OpenAIDecisionModel(
            provider=prov,
            model_id=cfg.cascade.tier1_model,
            base_url=cfg.cascade.tier1_base_url,
            api_key_env=cfg.cascade.tier1_api_key_env,
            temperature=cfg.cascade.tier1_temperature,
            max_tokens=cfg.cascade.tier1_max_tokens,
            timeout_s=cfg.cascade.tier1_timeout_s,
            confidence_agg="mean",
            qos_archetypes=archetypes,
            rate_limiter=RateLimiter(cfg.rate_limit.tier1_min_interval_s),
            max_retries=cfg.rate_limit.max_retries,
            backoff_base_s=cfg.rate_limit.backoff_base_s,
            backoff_max_s=cfg.rate_limit.backoff_max_s,
        )
    return GeminiDecisionModel(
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


def is_valid_simplex(weights: Dict[str, float], attrs: Tuple[str, ...]) -> bool:
    if set(weights.keys()) != set(attrs):
        return False
    vals = list(weights.values())
    return all(np.isfinite(v) and v >= 0.0 for v in vals) and abs(sum(vals) - 1.0) < 1e-5


def safe_wilcoxon_p(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    if len(diff) < 2 or np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        res = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        p = float(res.pvalue)
        return 1.0 if np.isnan(p) else p
    except ValueError:
        return 1.0


def calibration_bins(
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


def parse_csv_arg(raw: Optional[str], default_val: str) -> List[str]:
    if raw is None or not raw.strip():
        return [default_val]
    items = [item.strip() for item in raw.split(",") if item.strip()]
    return items if items else [default_val]


def summarize_df_metrics(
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


def evaluate_model_pair(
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
        cache_path=None if args.dry_run else Path(cfg.paths.t2_cache_path).with_name("non_decoupled_llm_cache.jsonl"),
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
                "top1_hit": int(reg <= cfg.eval.top1_hit_regret_tol),
                "ndcg@5": ndcg5,
                "w_cos_sim": cos_sim,
                "w_mae": mae,
                "latency_ms": lat_ms,
                "t1_cost_usd": c_t1,
                "t2_cost_usd": c_t2,
                "total_cost_usd": c_t1 + c_t2,
                "write_back_poison": int(tier_used == "index" and reg > cfg.eval.write_back_poison_regret_threshold),
                "fallback_triggered": int(fallback_triggered),
                "valid_weights": bool(is_valid_simplex(weights, attrs)),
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
            t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg.pricing, t2_model_name)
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
        stream_seed = base_seed + cfg.eval.stream_seed_offset + s_idx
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
            confidence_threshold=(
                args.local_margin_threshold
                if args.local_margin_threshold is not None
                else cfg.calibration.local_margin_threshold
            ),
            write_back_tier1=True,
            write_back_confidence_threshold=(
                args.local_margin_threshold
                if args.local_margin_threshold is not None
                else cfg.calibration.local_margin_threshold
            ),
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
            pool_seed = base_seed + cfg.eval.test_seed_offset + p_idx
            pass_kind = "warm" if task.task_key in seen_tasks else "cold"
            seen_tasks.add(task.task_key)

            p2 = t2_cache.predict(
                t2_ctrl, q_text, pool, cfg.llm.provider, t2_model_name,
                "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override=None,
            )
            c2 = t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, t2_model_name)
            t_s = time.perf_counter()
            r2 = score_pool(pool, p2.weights, p2.strategy)
            s_ms = (time.perf_counter() - t_s) * 1000.0
            _record(
                "agent_full_t2", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                p2.weights, "llm", p2.latency_ms + s_ms, 0.0, c2, p2.fallback_triggered,
                strategy=p2.strategy, prompt_tokens=p2.input_tokens, completion_tokens=p2.output_tokens, ranking=r2,
            )

            p2_dir = t2_cache.predict(
                t2_direct_ctrl, q_text, pool, cfg.llm.provider, t2_model_name,
                "DirectWeightReasoner_NoArchetypes", s_hash, cfg.llm.temperature, strategy_override=None,
            )
            c2_dir = t2_cost_usd(p2_dir.input_tokens, p2_dir.output_tokens, cfg.pricing, t2_model_name)
            t_s_dir = time.perf_counter()
            r2_dir = score_pool(pool, p2_dir.weights, p2_dir.strategy)
            s_ms_dir = (time.perf_counter() - t_s_dir) * 1000.0
            _record(
                "direct_weight_ood_ablation", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                p2_dir.weights, "llm", p2_dir.latency_ms + s_ms_dir, 0.0, c2_dir, p2_dir.fallback_triggered,
                strategy=p2_dir.strategy, prompt_tokens=p2_dir.input_tokens, completion_tokens=p2_dir.output_tokens, ranking=r2_dir,
            )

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

            nd_res = non_decoupled.decide(q_text, pool, strategy_override=None)
            c_nd = (
                t2_cost_usd(nd_res.small_prompt_tokens, nd_res.small_completion_tokens, cfg.pricing, small_model_name)
                + t2_cost_usd(nd_res.large_prompt_tokens, nd_res.large_completion_tokens, cfg.pricing, t2_model_name)
            )
            _record(
                "non_decoupled_llm_cascade", pass_kind, q_kind, task, pool, pool_seed, stream_seed,
                nd_res.weights, nd_res.tier, nd_res.latency_seconds * 1000.0, 0.0, c_nd, nd_res.fallback_triggered,
                strategy=nd_res.strategy, prompt_tokens=nd_res.prompt_tokens, completion_tokens=nd_res.completion_tokens, ranking=nd_res.ranking,
            )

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


def build_sweep_rows(
    pair_df: pd.DataFrame,
    t2_model_name: str,
    emb_model_name: str,
    methods: Sequence[str],
    pair_hv: Dict[str, float],
    pair_lat: Dict[str, Dict[str, float]],
    pair_tok: Dict[str, Dict[str, float]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for m_name in methods:
        sub_m = pair_df[pair_df["method"] == m_name]
        if len(sub_m) == 0:
            continue
        rows.append(
            {
                "tier2_model": t2_model_name,
                "embedder_model": emb_model_name,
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
    return rows


def compute_family_clustered_significance(
    df: pd.DataFrame,
    methods: Sequence[str],
    baseline_method: str = "cascade_full_t0_t1_t2",
) -> Dict[str, Dict[str, float]]:
    ours_fam = df[df["method"] == baseline_method].groupby("family_id")["regret"].mean()
    baselines = [m for m in methods if m != baseline_method]
    raw_ps: List[float] = []
    sig_records: Dict[str, Dict[str, float]] = {}
    for bm in baselines:
        bm_fam = df[df["method"] == bm].groupby("family_id")["regret"].mean()
        common = ours_fam.index.intersection(bm_fam.index)
        x_v = ours_fam.loc[common].to_numpy(dtype=float)
        y_v = bm_fam.loc[common].to_numpy(dtype=float)
        p_raw = safe_wilcoxon_p(x_v, y_v)
        raw_ps.append(p_raw)
        sig_records[bm] = {
            "n_families": int(len(common)),
            "p_raw": p_raw,
            "cliffs_delta": cliffs_delta(x_v, y_v),
        }
    adj_ps = holm_bonferroni(raw_ps)
    for bm, p_adj in zip(baselines, adj_ps):
        sig_records[bm]["p_holm"] = float(p_adj)
    return sig_records
