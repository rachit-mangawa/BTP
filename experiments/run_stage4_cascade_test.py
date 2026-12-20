#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tabulate import tabulate

from _dry_run import DryRunEmbedder, DryRunSystem1
from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from cascade_qos.data.tasks import CLOUD_IAAS_TASK_PROFILE_BY_KEY, CLOUD_IAAS_TASKS
from cascade_qos.eval.metrics import (
    binary_expected_calibration_error,
    brier_score,
    ndcg_at_k,
    regret,
    warm_t0_hit_rate,
    weight_cosine_similarity,
    weight_mae,
)
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier0_index import ExactHashIndex, SemanticIndex, SentenceTransformerEmbedder
from cascade_qos.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1
from cascade_qos.tiers.tier2_llm import (
    AgentController,
    DirectWeightReasoner,
    MockBackend,
    Tier2LLMCache,
    build_backend_from_config,
)
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool
from run_stage3_indexer_decision import CLOUD_IAAS_PARAPHRASES


def _t2_cost_usd(in_tok: int, out_tok: int, cfg_pricing: Any, model_name: str) -> float:
    m_price = cfg_pricing.models.get(model_name, {})
    in_rate = float(m_price.get("input_per_1m_usd", cfg_pricing.default_input_per_1m_usd))
    out_rate = float(m_price.get("output_per_1m_usd", cfg_pricing.default_output_per_1m_usd))
    return (in_tok / 1e6) * in_rate + (out_tok / 1e6) * out_rate


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Held-Out Test Evaluation (last 20 pools).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--locked-params", default="results/runs/stage4_locked_params.json")
    parser.add_argument("--t1-cache", default="results/cache/tier1_decision_cache.jsonl")
    parser.add_argument("--t2-cache", default="results/cache/tier2_llm_cache.jsonl")
    parser.add_argument("--local-margin-threshold", type=float, default=0.12)
    args = parser.parse_args()

    cfg = load_config(args.config)
    locked = json.loads(Path(args.locked_params).read_text(encoding="utf-8"))
    tau_t0 = float(locked["tau_t0_star"])
    tau_t1 = float(locked["tau_t1_star"])
    tau_write = float(locked.get("tau_write_star", cfg.cascade.write_back_confidence_threshold))
    tau_margin = float(locked.get("tau_margin_star", args.local_margin_threshold))
    allow_t2_wb = False  # ADR-003: never write Tier 2 decisions back to Tier 0 in Stage 4

    base_seed = cfg.cloud_iaas.seed
    pool_size = cfg.cloud_iaas.pool_size
    n_pools = args.n_pools if args.n_pools is not None else (2 if args.dry_run else 20)

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 4 test on synthetic data")

    test_pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(10, 10 + n_pools)
    ]

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)
    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            embedder: Any = DryRunEmbedder()
            t1_cloud: Any = DryRunSystem1(confidence=0.75)
            t1_cloud.model_id = "dry_run_t1"
            t1_cloud.mode = "choice"
            w_eq = {c: 1.0 / len(attrs) for c in attrs}
            t2_backend: Any = MockBackend(
                fixed_response=json.dumps({"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run"})
            )
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
            t2_cache = Tier2LLMCache(tmp_dir / "t2_cache.jsonl")
            tasks_list = CLOUD_IAAS_TASKS[:3]
        else:
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            embedder.warmup()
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
            t2_backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            t2_cache = Tier2LLMCache(args.t2_cache)
            tasks_list = CLOUD_IAAS_TASKS

        t1_local = LocalEmbeddingTier1(
            embedder=embedder,
            archetypes=archetypes,
            mode="nearest",
            confidence_signal="margin",
        )
        t1_local.warmup()

        t2_ctrl = AgentController(
            backend=t2_backend,
            attribute_cols=attrs,
            memory_path=tmp_dir / "memory.jsonl" if args.dry_run else cfg.cloud_iaas.cloud_iaas_memory_path,
            tool_menu=tool_menu,
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
        )
        t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

        score_pool(test_pools[0], {c: 1.0 / len(attrs) for c in attrs}, "weighted_sum")

        warm_queries = []
        for task in tasks_list:
            warm_queries.append(("exact", task.description, task))
            for p_text in CLOUD_IAAS_PARAPHRASES[task.task_key]:
                warm_queries.append(("paraphrased", p_text, task))

        rows: List[Dict[str, Any]] = []

        def _record(
            method: str,
            pass_kind: str,
            q_kind: str,
            task: Any,
            pool: CandidatePool,
            pool_seed: int,
            weights: Dict[str, float],
            tier_used: str,
            lat_ms: float,
            c_t1: float,
            c_t2: float,
            fallback_triggered: bool = False,
        ) -> None:
            scores = score_pool(pool, weights, "weighted_sum")
            reg = regret(pool.df, scores, task.weights, attrs)
            ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
            cos_sim = weight_cosine_similarity(weights, task.weights, attrs)
            mae = float(np.mean(list(weight_mae(weights, task.weights, attrs).values())))
            rows.append(
                {
                    "method": method,
                    "pass_kind": pass_kind,
                    "query_kind": q_kind,
                    "difficulty": task.tier,
                    "task_key": task.task_key,
                    "pool_seed": pool_seed,
                    "tier_used": tier_used,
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
            dec: Any,
            has_t1_cost: bool,
        ) -> None:
            c_t1 = t1_unit_cost if (has_t1_cost and dec.tier != "index") else 0.0
            c_t2 = (
                _t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg.pricing, cfg.llm.model)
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
                dec.weights,
                dec.tier,
                dec.latency_seconds * 1000.0,
                c_t1,
                c_t2,
                dec.fallback_triggered,
            )

        idx_cloud = SemanticIndex(tmp_dir / "cloud_warm.db", embedder)
        idx_exact = ExactHashIndex()
        idx_margin = SemanticIndex(tmp_dir / "margin_warm.db", embedder)
        idx_local = SemanticIndex(tmp_dir / "local_warm.db", embedder)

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

        # Cold Pass (pools x tasks; index is empty so cold=True, only p_idx==0 writes back for warm pass)
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for task in tasks_list:
                # 1. agent_full_t2
                p2 = t2_cache.predict(
                    t2_ctrl, task.description, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                t_s = time.perf_counter()
                score_pool(pool, p2.weights, "weighted_sum")
                s_ms = (time.perf_counter() - t_s) * 1000.0
                _record("agent_full_t2", "cold", "exact", task, pool, pool_seed, p2.weights, "llm", p2.latency_ms + s_ms, 0.0, c2, p2.fallback_triggered)

                # Cold pass: pass semantic_index=None for p_idx > 0? No, index only gets populated at p_idx == 0 if we
                # keep a separate cold_ctrl or pass allow_write_back=(p_idx == 0) after warm? Wait: if p_idx == 0 writes
                # to idx_cloud, then p_idx == 1 would hit idx_cloud! So for true cold pass, we run with empty index
                # on p_idx > 0 by temporarily detaching or using a separate cold pass, OR only write back on p_idx == 0
                # after the cold pass! Wait: let's keep exact parity with original: in original, p_idx == 0 populated
                # idx_cloud ONLY for the warm pass (cold pass never queried idx_cloud!).
                # So in cold pass, we call decide_with_caches on a controller with semantic_index=None (no T0 lookup),
                # and for p_idx == 0 we let ctrl_cloud/etc. populate their T0 index, OR we temporarily set
                # ctrl.semantic_index during warm pass! Even cleaner: during cold pass, if p_idx == 0 we populate
                # idx_* via a helper or run ctrl_* with semantic_index=None and add to idx_* if p_idx == 0,
                # OR use `cold_ctrl` with `semantic_index=None`? No, if `CascadeController` handles write-back,
                # we can pass `cold_ctrl`? No, `idx_*` is populated by `CascadeController` itself!
                # Actually, in `test_pools`, `p_idx == 0` has no prior entries in `idx_*`, and if we populate `idx_*`
                # at `p_idx == len(test_pools) - 1` (the last cold pool!) instead of `p_idx == 0`, then `p_idx = 0..18`
                # are ALL genuinely cold (empty `idx_*`) AND `p_idx == 19` writes back the exact same 24 tasks into `idx_*`
                # for the warm pass! That's completely equivalent since `t1_cache` and `t2_cache` are query-only (pool-independent)!
                wb_cold = p_idx == (len(test_pools) - 1)
                for m_name, ctrl_m, t1_c, t1_lbl, has_t1_c in (
                    ("cascade_full_t0_t1_t2", ctrl_cloud, t1_cache, "decision", True),
                    ("exact_hash_t0_t1_t2", ctrl_exact, t1_cache, "decision", True),
                    ("cascade_local_t1_t2", ctrl_local, None, "local_embed", False),
                    ("margin_router_t0_t2", ctrl_margin, None, "local_embed", False),
                ):
                    dec = ctrl_m.decide_with_caches(
                        task.description,
                        pool,
                        t1_cache=t1_c,
                        t2_cache=t2_cache,
                        strategy_override="weighted_sum",
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=cfg.llm.model,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label=t1_lbl,
                        allow_write_back=wb_cold,
                    )
                    _record_cascade_dec(m_name, "cold", "exact", task, pool, pool_seed, dec, has_t1_c)

        # Warm Pass (pools x queries)
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for q_kind, q_text, task in warm_queries:
                # 1. agent_full_t2
                p2 = t2_cache.predict(
                    t2_ctrl, q_text, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                t_s = time.perf_counter()
                score_pool(pool, p2.weights, "weighted_sum")
                s_ms = (time.perf_counter() - t_s) * 1000.0
                _record("agent_full_t2", "warm", q_kind, task, pool, pool_seed, p2.weights, "llm", p2.latency_ms + s_ms, 0.0, c2, p2.fallback_triggered)

                for m_name, ctrl_m, t1_c, t1_lbl, has_t1_c in (
                    ("cascade_full_t0_t1_t2", ctrl_cloud, t1_cache, "decision", True),
                    ("exact_hash_t0_t1_t2", ctrl_exact, t1_cache, "decision", True),
                    ("cascade_local_t1_t2", ctrl_local, None, "local_embed", False),
                    ("margin_router_t0_t2", ctrl_margin, None, "local_embed", False),
                ):
                    dec = ctrl_m.decide_with_caches(
                        q_text,
                        pool,
                        t1_cache=t1_c,
                        t2_cache=t2_cache,
                        strategy_override="weighted_sum",
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=cfg.llm.model,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label=t1_lbl,
                        allow_write_back=True,
                    )
                    _record_cascade_dec(m_name, "warm", q_kind, task, pool, pool_seed, dec, has_t1_c)

        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = runs_dir / "stage4_cloud_iaas_test.csv"
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)

        methods = ("agent_full_t2", "cascade_full_t0_t1_t2", "exact_hash_t0_t1_t2", "margin_router_t0_t2", "cascade_local_t1_t2")
        print(f"\n=== Stage 4 Test Split ({n_pools} pools, tau_T0*={tau_t0}, tau_T1*={tau_t1}, tau_write*={tau_write}, tau_margin*={tau_margin}) ===")
        diff_rows = []
        for method in methods:
            for diff in ("easy", "medium", "hard"):
                sub = df[(df["method"] == method) & (df["difficulty"] == diff)]
                if len(sub) == 0:
                    continue
                diff_rows.append([
                    method, diff, len(sub),
                    f"{sub['regret'].mean():.4f}", f"{sub['top1_hit'].mean():.4f}",
                    f"{sub['w_mae'].mean():.4f}", f"{sub['latency_ms'].median():.1f}",
                    f"${sub['total_cost_usd'].mean() * 1000.0:.4f}",
                ])
        print(tabulate(diff_rows, headers=["method", "difficulty", "n", "regret", "top1_hit", "w_mae", "lat_p50_ms", "cost_per_1k"], tablefmt="github"))

        pw_rows = []
        for method in methods:
            method_df = df[df["method"] == method]
            for pk in ("cold", "warm"):
                sub = method_df[method_df["pass_kind"] == pk]
                hits = sub[sub["tier_used"] == "index"]
                poison = float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0
                t0_hit_pct = (
                    warm_t0_hit_rate(method_df["tier_used"].tolist(), method_df["pass_kind"].tolist(), warm_label="warm")
                    * 100.0
                    if pk == "warm"
                    else float((sub["tier_used"] == "index").mean() * 100.0)
                )
                pw_rows.append([
                    method, pk, len(sub),
                    f"{t0_hit_pct:.1f}%",
                    f"{(sub['tier_used'] == 'llm').mean() * 100.0:.1f}%",
                    f"{sub['latency_ms'].median():.1f}",
                    f"${sub['total_cost_usd'].mean() * 1000.0:.4f}",
                    f"{sub['regret'].mean():.4f}",
                    f"{poison:.2f}%",
                ])
        print("\n=== Stage 4 Test Split: Cold vs Warm ===")
        print(tabulate(pw_rows, headers=["method", "pass", "n", "t0_hit%", "t2_esc%", "lat_p50_ms", "cost_per_1k", "regret", "poison%"], tablefmt="github"))
        print(f"\nSaved: {out_path} (synthetic_rows={int(df['is_synthetic_data'].sum())})")

        iso_x = np.asarray(locked.get("iso_x_thresholds", []), dtype=float)
        iso_y = np.asarray(locked.get("iso_y_thresholds", []), dtype=float)
        if len(iso_x) >= 2 and len(iso_x) == len(iso_y):
            test_confs: List[float] = []
            test_errs: List[float] = []
            for pool in test_pools:
                for _, q_text, task in warm_queries:
                    p1_cal = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                    sc_cal = score_pool(pool, p1_cal.weights, "weighted_sum")
                    reg_cal = regret(pool.df, sc_cal, task.weights, attrs)
                    test_confs.append(float(p1_cal.confidence))
                    test_errs.append(1.0 if reg_cal > 1e-9 else 0.0)
            confs_arr = np.asarray(test_confs, dtype=float)
            errs_arr = np.asarray(test_errs, dtype=float)
            p_err_pre = np.clip(1.0 - confs_arr, 0.0, 1.0)
            p_err_post = np.clip(np.interp(confs_arr, iso_x, iso_y), 0.0, 1.0)

            def _rel_bins(p_err: np.ndarray, errs: np.ndarray, n_bins: int = 10) -> List[Dict[str, float]]:
                p_acc = 1.0 - p_err
                y_acc = 1.0 - errs
                edges = np.linspace(0.0, 1.0, n_bins + 1)
                bins_out: List[Dict[str, float]] = []
                for idx in range(n_bins):
                    lo, hi = edges[idx], edges[idx + 1]
                    mask = (p_acc >= lo) & (p_acc <= hi) if idx == n_bins - 1 else (p_acc >= lo) & (p_acc < hi)
                    cnt = int(mask.sum())
                    if cnt > 0:
                        bins_out.append({
                            "bin_center": float(0.5 * (lo + hi)),
                            "pred_acc": float(p_acc[mask].mean()),
                            "emp_acc": float(y_acc[mask].mean()),
                            "count": cnt,
                        })
                return bins_out

            heldout_cal = {
                "n_obs": len(confs_arr),
                "pre_ece": binary_expected_calibration_error(p_err_pre, errs_arr),
                "post_ece": binary_expected_calibration_error(p_err_post, errs_arr),
                "pre_brier": brier_score(p_err_pre, errs_arr),
                "post_brier": brier_score(p_err_post, errs_arr),
                "pre_bins": _rel_bins(p_err_pre, errs_arr),
                "post_bins": _rel_bins(p_err_post, errs_arr),
            }
            cal_out = runs_dir / "stage4_heldout_calibration.json"
            cal_out.write_text(json.dumps(heldout_cal, indent=2), encoding="utf-8")
            print(f"\n=== Stage 4 Held-Out Test Calibration ({n_pools} pools, n={heldout_cal['n_obs']}) ===")
            print(json.dumps(heldout_cal, indent=2))

        fb_summary: Dict[str, Any] = {}
        for m in methods:
            sub_m = df[df["method"] == m]
            fb_summary[m] = {
                "n_queries": int(len(sub_m)),
                "n_fallbacks": int(sub_m["fallback_triggered"].sum()),
                "fallback_rate": float(sub_m["fallback_triggered"].mean()) if len(sub_m) else 0.0,
            }
        summary_out = runs_dir / "stage4_summary.json"
        summary_out.write_text(json.dumps({"fallback_summary": fb_summary}, indent=2), encoding="utf-8")
        print(f"\nSaved fallback summary: {summary_out}")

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
            ctrl_c_para.decide_with_caches(
                task.description,
                test_pools[0],
                t1_cache=t1_cache,
                t2_cache=t2_cache,
                strategy_override="weighted_sum",
                schema_hash_str=s_hash,
                llm_provider=cfg.llm.provider,
                llm_model=cfg.llm.model,
                reasoner_mode="DirectWeightReasoner",
                llm_temperature=cfg.llm.temperature,
                tier1_label="decision",
                allow_write_back=True,
            )
            ctrl_e_para.decide_with_caches(
                task.description,
                test_pools[0],
                t1_cache=t1_cache,
                t2_cache=t2_cache,
                strategy_override="weighted_sum",
                schema_hash_str=s_hash,
                llm_provider=cfg.llm.provider,
                llm_model=cfg.llm.model,
                reasoner_mode="DirectWeightReasoner",
                llm_temperature=cfg.llm.temperature,
                tier1_label="decision",
                allow_write_back=True,
            )

        para_queries = [(qk, qt, t) for qk, qt, t in warm_queries if qk == "paraphrased"]
        for p_idx, pool in enumerate(test_pools):
            pool_seed = base_seed + 10 + p_idx
            for q_kind, q_text, task in para_queries:
                for method_name, ctrl_p in (("cascade_full_t0_t1_t2", ctrl_c_para), ("exact_hash_t0_t1_t2", ctrl_e_para)):
                    dec_p = ctrl_p.decide_with_caches(
                        q_text,
                        pool,
                        t1_cache=t1_cache,
                        t2_cache=t2_cache,
                        strategy_override="weighted_sum",
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=cfg.llm.model,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label="decision",
                        allow_write_back=False,
                    )
                    ct1 = t1_unit_cost if dec_p.tier != "index" else 0.0
                    ct2 = (
                        _t2_cost_usd(dec_p.prompt_tokens, dec_p.completion_tokens, cfg.pricing, cfg.llm.model)
                        if dec_p.tier == "llm"
                        else 0.0
                    )
                    reg_p = regret(pool.df, dec_p.ranking, task.weights, attrs)
                    para_rows.append(
                        {
                            "method": method_name,
                            "pass_kind": "warm",
                            "query_kind": q_kind,
                            "difficulty": task.tier,
                            "task_key": task.task_key,
                            "pool_seed": pool_seed,
                            "tier_used": dec_p.tier,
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
                            "is_synthetic_data": False,
                        }
                    )

        para_df = pd.DataFrame(para_rows)
        para_out = runs_dir / "stage4_cloud_iaas_paraphrase_ablation.csv"
        para_df.to_csv(para_out, index=False)
        para_summary = []
        for method_name in ("cascade_full_t0_t1_t2", "exact_hash_t0_t1_t2"):
            sub_p = para_df[para_df["method"] == method_name]
            hits_p = sub_p[sub_p["tier_used"] == "index"]
            poison_p = float(hits_p["write_back_poison"].mean() * 100.0) if len(hits_p) else 0.0
            para_summary.append([
                method_name,
                len(sub_p),
                f"{warm_t0_hit_rate(sub_p['tier_used'].tolist(), sub_p['pass_kind'].tolist()) * 100.0:.1f}%",
                f"{sub_p['latency_ms'].median():.1f}",
                f"{np.percentile(sub_p['latency_ms'], 95):.1f}",
                f"${sub_p['total_cost_usd'].mean() * 1000.0:.4f}",
                f"{sub_p['top1_hit'].mean():.4f}",
                f"{poison_p:.2f}%",
            ])
        print("\n=== Stage 4 Paraphrased Warm Stream (Exact-Populated T0 -> Paraphrases x Pools) ===")
        print(tabulate(para_summary, headers=["method", "n", "warm_t0_hit%", "warm_p50_ms", "warm_p95_ms", "cost_per_1k", "top1_hit", "warm_poison%"], tablefmt="github"))
        print(f"Saved: {para_out} (synthetic_rows={int(para_df['is_synthetic_data'].sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
