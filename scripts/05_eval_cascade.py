#!/usr/bin/env python3
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tabulate import tabulate

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from _dry_run import DryRunEmbedder, DryRunSystem1
from _common import (
    build_sweep_rows,
    build_t1_cloud_model,
    calibration_bins,
    compute_family_clustered_significance,
    evaluate_model_pair,
    is_valid_simplex,
    load_validated_cloud_iaas_pools,
    parse_csv_arg,
    summarize_df_metrics,
    t2_cost_usd,
)
from scripts.analysis.stage_figures import export_no_query_untouched_table
from scripts.config import load_config
from scripts.data.tasks import CLOUD_IAAS_SPLITS, CLOUD_IAAS_TASK_PROFILE_BY_KEY
from scripts.eval.metrics import (
    DEFAULT_LOCKED_NADIR,
    best_per_pool_oracle_utility,
    binary_expected_calibration_error,
    brier_score,
    latency_p50_p95_p99,
    ndcg_at_k,
    weight_cosine_similarity,
    weight_mae,
)
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.backends import MockBackend, build_backend_from_config
from scripts.tiers.cascade import CascadeController, compute_pool_perception, select_mcdm_strategy
from scripts.tiers.tier0_index import ExactHashIndex, SemanticIndex, SentenceTransformerEmbedder
from scripts.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from scripts.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES
from scripts.tiers.tier2_cache import Tier2LLMCache
from scripts.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Held-Out Test Evaluation (CLOUD_IAAS_SPLITS['test']).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--n-stream-seeds", type=int, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--tables-dir", type=str, default=None)
    parser.add_argument("--locked-params", default=None)
    parser.add_argument("--t1-cache", default=None)
    parser.add_argument("--t2-cache", default=None)
    parser.add_argument("--local-margin-threshold", type=float, default=None)
    parser.add_argument("--small-model", type=str, default=None)
    parser.add_argument("--tier2-models", type=str, default=None, help="Comma-separated Tier 2 LLM models to sweep.")
    parser.add_argument("--embedder-models", type=str, default=None, help="Comma-separated Tier 0 embedders to sweep.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    locked_path = Path(args.locked_params or cfg.paths.locked_params_path)
    t1_cache_path = args.t1_cache or cfg.paths.t1_cache_path
    t2_cache_path = args.t2_cache or cfg.paths.t2_cache_path
    local_margin_thr = (
        args.local_margin_threshold
        if args.local_margin_threshold is not None
        else cfg.calibration.local_margin_threshold
    )

    locked = json.loads(locked_path.read_text(encoding="utf-8"))
    tau_t0 = float(locked["tau_t0_star"])
    tau_t1 = float(locked["tau_t1_star"])
    tau_write = float(locked.get("tau_write_star", cfg.cascade.write_back_confidence_threshold))
    tau_margin = float(locked.get("tau_margin_star", local_margin_thr))
    tau_cost_matched = float(locked.get("tau_t1_cost_matched", max(0.35, tau_t1 - 0.10)))
    allow_t2_wb = bool(cfg.cascade.allow_tier2_write_back)

    tier2_models = parse_csv_arg(args.tier2_models, cfg.llm.model)
    embedder_models = parse_csv_arg(args.embedder_models, cfg.cascade.embedder_model)

    base_seed = cfg.cloud_iaas.seed
    pool_size = cfg.cloud_iaas.pool_size
    n_pools = args.n_pools if args.n_pools is not None else (
        cfg.eval.dry_run_n_pools if args.dry_run else cfg.eval.test_n_pools
    )
    n_stream_seeds = max(
        1,
        int(args.n_stream_seeds if args.n_stream_seeds is not None else cfg.eval.n_stream_seeds),
    )

    _, test_pools = load_validated_cloud_iaas_pools(
        cfg.paths.data_dir,
        pool_size=pool_size,
        base_seed=base_seed,
        n_pools=n_pools,
        seed_offset=cfg.eval.test_seed_offset,
        caller_name="Stage 4 test",
    )

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = tuple(CLOUD_IAAS_ATTRIBUTE_COLUMNS)
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)
    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}

    for strat in cfg.agent.tool_menu:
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
            t1_cloud = build_t1_cloud_model(cfg, archetypes)
            t1_cache = Tier1DecisionCache(t1_cache_path)
            t2_cache = Tier2LLMCache(t2_cache_path)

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
                pair_df, pair_ctx = evaluate_model_pair(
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

                pair_hv, _, _, pair_lat, pair_tok, _, _ = summarize_df_metrics(pair_df, METHODS_ORDER)
                sweep_rows.extend(
                    build_sweep_rows(pair_df, t2_m, emb_m, METHODS_ORDER, pair_hv, pair_lat, pair_tok)
                )

        assert primary_df is not None and primary_t2_ctrl is not None
        df = primary_df
        embedder = _get_embedder(primary_emb)
        t2_ctrl = primary_t2_ctrl
        t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = runs_dir / "cloud_iaas_test.csv"
        df.to_csv(out_path, index=False)

        sweep_out = runs_dir / "model_sweep.csv"
        pd.DataFrame(sweep_rows).to_csv(sweep_out, index=False)

        (
            hv_summary,
            regret_vec_summary,
            composite_profiles_summary,
            latency_stats,
            token_summary,
            strategy_counts,
            sla_summary,
        ) = summarize_df_metrics(df, METHODS_ORDER)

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

        sig_records = compute_family_clustered_significance(df, METHODS_ORDER)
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
        summary_out = runs_dir / "summary.json"
        summary_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        # Export No Query Left Untouched table (strictly separating ID Cold/Warm from OOD Hard)
        is_ood_mask = df["is_ood"].astype(bool) if "is_ood" in df.columns else pd.Series(False, index=df.index)
        regimes: Dict[str, pd.DataFrame] = {
            "Stable (Cold)": df[(df["pass_kind"] == "cold") & (~is_ood_mask)],
            "Stable (Warm)": df[(df["pass_kind"] == "warm") & (~is_ood_mask)],
            "OOD Hard": df[is_ood_mask],
        }
        if args.tables_dir:
            t_out_dir = Path(args.tables_dir)
        elif args.dry_run and args.runs_dir:
            t_out_dir = runs_dir.parent / "tables"
        else:
            t_out_dir = Path(cfg.paths.tables_dir)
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
                    test_errs.append(1.0 if reg_cal > cfg.eval.top1_hit_regret_tol else 0.0)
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
                "pre_bins": calibration_bins(1.0 - p_err_pre, 1.0 - errs_arr),
                "post_bins": calibration_bins(1.0 - p_err_post, 1.0 - errs_arr),
            }
            (runs_dir / "heldout_calibration.json").write_text(json.dumps(heldout_cal, indent=2), encoding="utf-8")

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
                        t2_cost_usd(dec_p.prompt_tokens, dec_p.completion_tokens, cfg.pricing, primary_t2)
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
                            "top1_hit": int(reg_p <= cfg.eval.top1_hit_regret_tol),
                            "ndcg@5": ndcg_at_k(pool.df, dec_p.ranking, task.weights, attrs, k=5),
                            "w_cos_sim": weight_cosine_similarity(dec_p.weights, task.weights, attrs),
                            "w_mae": float(np.mean(list(weight_mae(dec_p.weights, task.weights, attrs).values()))),
                            "latency_ms": dec_p.latency_seconds * 1000.0,
                            "t1_cost_usd": ct1,
                            "t2_cost_usd": ct2,
                            "total_cost_usd": ct1 + ct2,
                            "write_back_poison": int(dec_p.tier == "index" and reg_p > cfg.eval.write_back_poison_regret_threshold),
                            "fallback_triggered": int(dec_p.fallback_triggered),
                            "valid_weights": bool(is_valid_simplex(dec_p.weights, attrs)),
                            "is_synthetic_data": False,
                        }
                    )
        para_df = pd.DataFrame(para_rows)
        para_out = runs_dir / "paraphrase_ablation.csv"
        para_df.to_csv(para_out, index=False)
        print(f"\nSaved: {out_path}, {sweep_out}, {summary_out}, {para_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
