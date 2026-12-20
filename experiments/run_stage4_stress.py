#!/usr/bin/env python3
"""Stage 4 Stress Tests on Cloud IaaS: Scalability, MCAR + Correlated Missingness, and Online Stream."""
from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from _dry_run import DryRunEmbedder, DryRunSystem1
from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from cascade_qos.data.preprocessing import impute_missing, inject_missingness, sample_candidate_pool
from cascade_qos.data.tasks import CLOUD_IAAS_TASK_PROFILE_BY_KEY, CLOUD_IAAS_TASKS
from cascade_qos.eval.metrics import compute_regret_vector, regret
from cascade_qos.eval.stress import inject_correlated_missingness
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier0_index import SemanticIndex, SentenceTransformerEmbedder
from cascade_qos.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES
from cascade_qos.tiers.tier2_llm import (
    AgentController,
    DirectWeightReasoner,
    MockBackend,
    Tier2LLMCache,
    build_backend_from_config,
)
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool
from run_stage3_indexer_decision import CLOUD_IAAS_PARAPHRASES

SCALABILITY_POOL_SIZES: Tuple[int, ...] = (25, 100, 500, 2507)
DEFAULT_SLA_LATENCY_MS: float = 200.0


def _t2_cost_usd(in_tok: int, out_tok: int, cfg_pricing: Any, model_name: str) -> float:
    m_price = cfg_pricing.models.get(model_name, {})
    in_rate = float(m_price.get("input_per_1m_usd", cfg_pricing.default_input_per_1m_usd))
    out_rate = float(m_price.get("output_per_1m_usd", cfg_pricing.default_output_per_1m_usd))
    return (in_tok / 1e6) * in_rate + (out_tok / 1e6) * out_rate


def _decision_cost_per_1k(dec: Any, cfg_pricing: Any, model_name: str) -> float:
    if dec.tier == "index":
        return 0.0
    if dec.tier in ("decision", "local_embed", "laya"):
        return float(cfg_pricing.tier1_per_1k_calls_usd)
    return _t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg_pricing, model_name) * 1000.0


def _load_locked_thresholds(locked_path: Path, cfg: Any) -> Tuple[float, float]:
    if locked_path.is_file():
        locked = json.loads(locked_path.read_text(encoding="utf-8"))
        return float(locked["tau_t0_star"]), float(locked["tau_t1_star"])
    return float(cfg.cascade.similarity_threshold), float(cfg.cascade.confidence_threshold)


def _evict_t0_ttl_and_capacity(
    idx: SemanticIndex,
    entries: List[Tuple[int, str]],
    current_step: int,
    ttl_steps: int,
    max_entries: int,
) -> Tuple[List[Tuple[int, str]], int]:
    """Enforce TTL expiry and bounded-capacity FIFO eviction on SemanticIndex."""
    expired = [txt for step, txt in entries if (current_step - step) >= ttl_steps]
    kept = [(step, txt) for step, txt in entries if (current_step - step) < ttl_steps]
    while len(kept) > max_entries:
        _, evicted_txt = kept.pop(0)
        expired.append(evicted_txt)
    if expired:
        with idx._lock:
            conn = sqlite3.connect(idx.db_path)
            try:
                for txt in set(expired):
                    conn.execute("DELETE FROM intent_index WHERE task_text = ?", (txt,))
                conn.commit()
            finally:
                conn.close()
    return kept, len(expired)


def _t0_size(idx: SemanticIndex) -> int:
    with idx._lock:
        conn = sqlite3.connect(idx.db_path)
        try:
            row = conn.execute("SELECT COUNT(*) FROM intent_index").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()


def run_stage4_scalability(
    norm_df: pd.DataFrame,
    attrs: Sequence[str],
    ctrl: CascadeController,
    tasks: Sequence[Any],
    t1_cache: Tier1DecisionCache,
    t2_cache: Tier2LLMCache,
    s_hash: str,
    cfg: Any,
    pool_sizes: Sequence[int] = SCALABILITY_POOL_SIZES,
    n_repeats: int = 3,
    seed: int = 2000,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for ps in pool_sizes:
        effective_n = min(int(ps), len(norm_df))
        replace = int(ps) > len(norm_df)
        for rep in range(n_repeats):
            pool_df = sample_candidate_pool(norm_df, n=int(ps), seed=seed + rep, replace=replace)
            pool = CandidatePool(pool_df, attrs, is_synthetic_data=False)
            for task in tasks:
                ref_w = task.weights
                t_mcdm0 = time.perf_counter()
                mcdm_rank = score_pool(pool, ref_w, "weighted_sum")
                mcdm_ms = (time.perf_counter() - t_mcdm0) * 1000.0
                mcdm_r = regret(pool.df, mcdm_rank, ref_w, attrs)
                rows.append({
                    "pool_size": int(ps),
                    "effective_pool_size": effective_n,
                    "repeat": rep,
                    "task_key": task.task_key,
                    "condition": "mcdm_only",
                    "tier": "mcdm",
                    "latency_ms": round(mcdm_ms, 4),
                    "regret": round(mcdm_r, 6),
                    "cost_usd_per_1k": 0.0,
                    "selection_quality_regret": round(mcdm_r, 6),
                    "latency_sla_regret": round(max(0.0, (mcdm_ms - DEFAULT_SLA_LATENCY_MS) / DEFAULT_SLA_LATENCY_MS), 6),
                    "is_synthetic_data": False,
                })

                dec = ctrl.decide_with_caches(
                    task.description,
                    pool,
                    t1_cache=t1_cache,
                    t2_cache=t2_cache,
                    strategy_override=None,
                    schema_hash_str=s_hash,
                    llm_provider=cfg.llm.provider,
                    llm_model=cfg.llm.model,
                    reasoner_mode="DirectWeightReasoner",
                    llm_temperature=cfg.llm.temperature,
                    tier1_label="decision",
                    allow_write_back=True,
                )
                cas_r = regret(pool.df, dec.ranking, ref_w, attrs)
                lat_ms = dec.latency_seconds * 1000.0
                cost_1k = _decision_cost_per_1k(dec, cfg.pricing, cfg.llm.model)
                rvec = compute_regret_vector(cas_r, cost_1k, 0.0, lat_ms, DEFAULT_SLA_LATENCY_MS)
                rows.append({
                    "pool_size": int(ps),
                    "effective_pool_size": effective_n,
                    "repeat": rep,
                    "task_key": task.task_key,
                    "condition": "cascade",
                    "tier": dec.tier,
                    "strategy": dec.strategy,
                    "latency_ms": round(lat_ms, 4),
                    "regret": round(cas_r, 6),
                    "cost_usd_per_1k": round(cost_1k, 6),
                    "selection_quality_regret": round(rvec["selection_quality_regret"], 6),
                    "latency_sla_regret": round(rvec["latency_sla_regret"], 6),
                    "is_synthetic_data": False,
                })
    return pd.DataFrame(rows)


def run_stage4_missingness(
    norm_df: pd.DataFrame,
    attrs: Sequence[str],
    ctrl: CascadeController,
    tasks: Sequence[Any],
    t1_cache: Tier1DecisionCache,
    t2_cache: Tier2LLMCache,
    s_hash: str,
    cfg: Any,
    n_pools: int = 5,
    pool_size: int = 200,
    seed: int = 3000,
) -> pd.DataFrame:
    slices = [
        ("clean", 0.0, ""),
        ("mcar", 0.10, "all"),
        ("mcar", 0.25, "all"),
        ("correlated", 0.10, "network_gbps"),
        ("correlated", 0.25, "network_gbps"),
    ]
    rows: List[Dict[str, Any]] = []
    for m_type, frac, col_name in slices:
        for pi in range(n_pools):
            clean_pool = sample_cloud_iaas_pool(norm_df, n=pool_size, seed=seed + pi)
            if m_type == "clean":
                eval_pool = clean_pool
            elif m_type == "mcar":
                masked_df = inject_missingness(clean_pool.df, attrs, fraction=frac, seed=seed + pi + int(frac * 100))
                imputed_df = impute_missing(masked_df, attrs, strategy=cfg.missingness.imputation_strategy)
                eval_pool = CandidatePool(imputed_df, attrs, is_synthetic_data=False)
            else:
                corrupted = inject_correlated_missingness(clean_pool, col=col_name, frac=frac, seed=seed + pi + int(frac * 100))
                imputed_df = impute_missing(corrupted.df, attrs, strategy=cfg.missingness.imputation_strategy)
                eval_pool = CandidatePool(imputed_df, attrs, is_synthetic_data=False)

            for task in tasks:
                ref_w = task.weights
                dec = ctrl.decide_with_caches(
                    task.description,
                    eval_pool,
                    t1_cache=t1_cache,
                    t2_cache=t2_cache,
                    strategy_override=None,
                    schema_hash_str=s_hash,
                    llm_provider=cfg.llm.provider,
                    llm_model=cfg.llm.model,
                    reasoner_mode="DirectWeightReasoner",
                    llm_temperature=cfg.llm.temperature,
                    tier1_label="decision",
                    allow_write_back=True,
                )
                r_val = regret(clean_pool.df, dec.ranking, ref_w, attrs)
                lat_ms = dec.latency_seconds * 1000.0
                cost_1k = _decision_cost_per_1k(dec, cfg.pricing, cfg.llm.model)
                rvec = compute_regret_vector(
                    r_val,
                    cost_1k,
                    0.0,
                    lat_ms,
                    DEFAULT_SLA_LATENCY_MS,
                    instability_regret=r_val if m_type != "clean" else 0.0,
                )
                rows.append({
                    "missingness_type": m_type,
                    "missing_fraction": frac,
                    "corrupted_col": col_name,
                    "pool_idx": pi,
                    "task_key": task.task_key,
                    "tier": dec.tier,
                    "strategy": dec.strategy,
                    "regret": round(r_val, 6),
                    "instability_missingness_regret": round(rvec["instability_missingness_regret"], 6),
                    "cost_usd_per_1k": round(cost_1k, 6),
                    "latency_ms": round(lat_ms, 4),
                    "is_synthetic_data": False,
                })
    return pd.DataFrame(rows)


def run_stage4_online_stream(
    norm_df: pd.DataFrame,
    attrs: Sequence[str],
    ctrl: CascadeController,
    idx: SemanticIndex,
    tasks: Sequence[Any],
    t1_cache: Tier1DecisionCache,
    t2_cache: Tier2LLMCache,
    s_hash: str,
    cfg: Any,
    n_requests: int = 60,
    rolling_window: int = 10,
    pool_size: int = 200,
    ttl_steps: int = 15,
    max_t0_entries: int = 8,
    seed: int = 4000,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    seen_items = [("seen_burst", t.task_key, t.description, t.weights) for t in tasks]
    para_items = [
        ("paraphrase_shift", t.task_key, p_text, t.weights)
        for t in tasks
        for p_text in CLOUD_IAAS_PARAPHRASES.get(t.task_key, [])
    ] or seen_items
    unseen_pool = [t for t in CLOUD_IAAS_TASKS if t.tier == "hard"] or list(tasks)
    novel_items = [("novel_shift", t.task_key, t.description, t.weights) for t in unseen_pool]

    phase_cut1 = max(1, n_requests // 3)
    phase_cut2 = max(phase_cut1 + 1, (2 * n_requests) // 3)

    rows: List[Dict[str, Any]] = []
    tiers_hist: List[str] = []
    t0_entries: List[Tuple[int, str]] = []
    seen_texts = set()
    cum_cas_cost = 0.0
    cum_llm_cost = 0.0
    baseline_call_cost = (1000.0 / 1e6) * cfg.pricing.default_input_per_1m_usd + (150.0 / 1e6) * cfg.pricing.default_output_per_1m_usd

    for req_i in range(n_requests):
        if req_i < phase_cut1:
            bucket = seen_items
        elif req_i < phase_cut2:
            bucket = para_items
        else:
            bucket = novel_items

        phase, task_key, desc, ref_w = bucket[int(rng.integers(0, len(bucket)))]
        t0_entries, n_evicted = _evict_t0_ttl_and_capacity(idx, t0_entries, req_i, ttl_steps, max_t0_entries)
        seen_texts = {txt for _, txt in t0_entries}

        pool = sample_cloud_iaas_pool(norm_df, n=pool_size, seed=seed + req_i)
        dec = ctrl.decide_with_caches(
            desc,
            pool,
            t1_cache=t1_cache,
            t2_cache=t2_cache,
            strategy_override=None,
            schema_hash_str=s_hash,
            llm_provider=cfg.llm.provider,
            llm_model=cfg.llm.model,
            reasoner_mode="DirectWeightReasoner",
            llm_temperature=cfg.llm.temperature,
            tier1_label="decision",
            allow_write_back=True,
        )
        if dec.tier == "decision" and desc not in seen_texts:
            t0_entries.append((req_i, desc))
            seen_texts.add(desc)

        r_val = regret(pool.df, dec.ranking, ref_w, attrs)
        lat_ms = dec.latency_seconds * 1000.0
        cost_1k = _decision_cost_per_1k(dec, cfg.pricing, cfg.llm.model)
        req_cost = cost_1k / 1000.0
        cum_cas_cost += req_cost
        cum_llm_cost += max(baseline_call_cost, req_cost)
        savings_pct = ((cum_llm_cost - cum_cas_cost) / cum_llm_cost * 100.0) if cum_llm_cost > 0 else 0.0

        tiers_hist.append(dec.tier)
        win = tiers_hist[-rolling_window:]
        wn = len(win)
        rvec = compute_regret_vector(r_val, cost_1k, 0.0, lat_ms, DEFAULT_SLA_LATENCY_MS)

        rows.append({
            "request_idx": req_i + 1,
            "phase": phase,
            "task_key": task_key,
            "tier": dec.tier,
            "strategy": dec.strategy,
            "regret": round(r_val, 6),
            "cache_evictions": n_evicted,
            "t0_index_size": _t0_size(idx),
            "rolling_t0_pct": round(sum(1 for t in win if t == "index") * 100.0 / wn, 2),
            "rolling_t1_pct": round(sum(1 for t in win if t in ("decision", "local_embed", "laya")) * 100.0 / wn, 2),
            "rolling_t2_pct": round(sum(1 for t in win if t == "llm") * 100.0 / wn, 2),
            "cost_usd_per_1k": round(cost_1k, 6),
            "cumulative_cost_savings_pct": round(savings_pct, 2),
            "latency_ms": round(lat_ms, 4),
            "selection_quality_regret": round(rvec["selection_quality_regret"], 6),
            "is_synthetic_data": False,
        })
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Cloud IaaS Stress Tests.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--locked-params", default="results/runs/stage4_locked_params.json")
    parser.add_argument("--t1-cache", default="results/cache/tier1_decision_cache.jsonl")
    parser.add_argument("--t2-cache", default="results/cache/tier2_llm_cache.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 4 stress tests on synthetic data")

    tau_t0, tau_t1 = _load_locked_thresholds(Path(args.locked_params), cfg)
    allow_t2_wb = False  # ADR-003: never write Tier 2 decisions back to Tier 0 in Stage 4

    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}
    s_hash = schema_hash(archetypes, attrs)
    tool_menu = tuple(cfg.agent.tool_menu)

    runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            embedder: Any = DryRunEmbedder()
            t1_model: Any = DryRunSystem1(confidence=0.85)
            t1_model.model_id = "dry_run_t1"
            t1_model.mode = "choice"
            w_eq = {c: 1.0 / len(attrs) for c in attrs}
            t2_backend: Any = MockBackend(
                fixed_response=json.dumps({"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run"})
            )
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
            t2_cache = Tier2LLMCache(tmp_dir / "t2_cache.jsonl")
            tasks = CLOUD_IAAS_TASKS[:2]
            mem_path: Path | str = tmp_dir / "memory.jsonl"
        else:
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            embedder.warmup()
            t1_model = GeminiDecisionModel(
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
            t2_backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            t2_cache = Tier2LLMCache(args.t2_cache)
            tasks = CLOUD_IAAS_TASKS[:4]
            mem_path = cfg.cloud_iaas.cloud_iaas_memory_path

        t2_ctrl = AgentController(
            backend=t2_backend,
            attribute_cols=attrs,
            memory_path=mem_path,
            tool_menu=tool_menu,
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
        )

        idx_scale = SemanticIndex(tmp_dir / "scale_idx.db", embedder)
        ctrl_scale = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_scale,
            system1_model=t1_model,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=cfg.cascade.write_back_confidence_threshold,
            allow_tier2_write_back=allow_t2_wb,
        )
        sc_df = run_stage4_scalability(
            norm_df, attrs, ctrl_scale, tasks, t1_cache, t2_cache, s_hash, cfg,
            pool_sizes=SCALABILITY_POOL_SIZES,
            n_repeats=1 if args.dry_run else cfg.scalability.n_repeats,
            seed=cfg.scalability.seed,
        )
        sc_df.to_csv(runs_dir / "stage4_scalability.csv", index=False)

        idx_miss = SemanticIndex(tmp_dir / "miss_idx.db", embedder)
        ctrl_miss = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_miss,
            system1_model=t1_model,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=cfg.cascade.write_back_confidence_threshold,
            allow_tier2_write_back=allow_t2_wb,
        )
        miss_df = run_stage4_missingness(
            norm_df, attrs, ctrl_miss, tasks, t1_cache, t2_cache, s_hash, cfg,
            n_pools=2 if args.dry_run else cfg.missingness.n_pools,
            pool_size=cfg.cloud_iaas.pool_size,
            seed=cfg.missingness.seed,
        )
        miss_df.to_csv(runs_dir / "stage4_missingness.csv", index=False)

        idx_stream = SemanticIndex(tmp_dir / "stream_idx.db", embedder)
        ctrl_stream = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=idx_stream,
            system1_model=t1_model,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=cfg.cascade.write_back_confidence_threshold,
            allow_tier2_write_back=allow_t2_wb,
        )
        onl_df = run_stage4_online_stream(
            norm_df, attrs, ctrl_stream, idx_stream, tasks, t1_cache, t2_cache, s_hash, cfg,
            n_requests=18 if args.dry_run else cfg.online_stream.n_requests,
            rolling_window=cfg.online_stream.rolling_window,
            pool_size=cfg.cloud_iaas.pool_size,
            seed=cfg.online_stream.seed,
        )
        onl_df.to_csv(runs_dir / "stage4_online_stream.csv", index=False)

    print(f"Saved Stage 4 stress CSVs to {runs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
