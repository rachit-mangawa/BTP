#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    binary_expected_calibration_error,
    brier_score,
    cliffs_delta,
    compute_regret_vector,
    holm_bonferroni,
    ndcg_at_k,
    pareto_hypervolume,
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
from cascade_qos.tiers.tier1_supervised import NonDecoupledLLMCascade, SupervisedWeightRegressor
from cascade_qos.tiers.tier2_llm import (
    AgentController,
    DirectWeightReasoner,
    MockBackend,
    Tier2LLMCache,
    build_backend_from_config,
)
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool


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
    args = parser.parse_args()

    cfg = load_config(args.config)
    locked = json.loads(Path(args.locked_params).read_text(encoding="utf-8"))
    tau_t0 = float(locked["tau_t0_star"])
    tau_t1 = float(locked["tau_t1_star"])
    tau_write = float(locked.get("tau_write_star", cfg.cascade.write_back_confidence_threshold))
    tau_margin = float(locked.get("tau_margin_star", args.local_margin_threshold))
    tau_cost_matched = float(locked.get("tau_t1_cost_matched", min(0.95, tau_t1 + 0.10)))
    allow_t2_wb = False  # ADR-003: never write Tier 2 decisions back to Tier 0 in Stage 4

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

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        all_test_tasks = CLOUD_IAAS_SPLITS["test"]
        if args.dry_run:
            embedder: Any = DryRunEmbedder()
            t1_cloud: Any = DryRunSystem1(confidence=0.75)
            t1_cloud.model_id = "dry_run_t1"
            t1_cloud.mode = "choice"
            w_eq = {c: 1.0 / len(attrs) for c in attrs}
            t2_backend: Any = MockBackend(
                fixed_response=json.dumps({"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run"})
            )
            small_backend: Any = MockBackend(
                fixed_response=json.dumps(
                    {"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run_small", "confidence": 0.65}
                )
            )
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
            t2_cache = Tier2LLMCache(tmp_dir / "t2_cache.jsonl")
            in_dist_sample = [t for t in all_test_tasks if not t.is_ood][:2]
            ood_sample = [t for t in all_test_tasks if t.is_ood][:2]
            tasks_list = in_dist_sample + ood_sample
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
            small_cfg = cfg.llm
            if args.small_model:
                small_cfg = cfg.llm.model_copy(update={"model": args.small_model})
            small_backend = build_backend_from_config(small_cfg, rate_limit=cfg.rate_limit)
            t2_cache = Tier2LLMCache(args.t2_cache)
            tasks_list = all_test_tasks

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

        t2_ctrl = AgentController(
            backend=t2_backend,
            attribute_cols=attrs,
            memory_path=tmp_dir / "memory.jsonl" if args.dry_run else cfg.cloud_iaas.cloud_iaas_memory_path,
            tool_menu=tool_menu,
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
        )
        t2_direct_ctrl = AgentController(
            backend=t2_backend,
            attribute_cols=attrs,
            memory_path=tmp_dir / "memory_direct.jsonl",
            tool_menu=tool_menu,
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=DirectWeightReasoner(archetypes=None),
        )
        small_model_name = args.small_model or cfg.llm.model
        non_decoupled = NonDecoupledLLMCascade(
            small_backend=small_backend,
            large_backend=t2_backend,
            attribute_cols=attrs,
            tool_menu=tool_menu,
            confidence_threshold=tau_t1,
            max_parse_retries=1,
            small_model_name=small_model_name,
            large_model_name=cfg.llm.model,
            temperature=cfg.llm.temperature,
            use_cache=True,
        )
        t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

        score_pool(test_pools[0], {c: 1.0 / len(attrs) for c in attrs}, "weighted_sum")

        base_queries: List[Tuple[str, str, Any]] = []
        for task in tasks_list:
            base_queries.append(("exact", task.description, task))
            for p_text in task.paraphrases:
                base_queries.append(("paraphrased", p_text, task))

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
                    "is_ood": bool(task.is_ood),
                    "family_id": str(task.family_id or task.task_key),
                    "task_key": task.task_key,
                    "pool_seed": pool_seed,
                    "stream_seed": stream_seed,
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
                stream_seed,
                dec.weights,
                dec.tier,
                dec.latency_seconds * 1000.0,
                c_t1,
                c_t2,
                dec.fallback_triggered,
            )

        for s_idx in range(n_stream_seeds):
            stream_seed = base_seed + 1000 + s_idx
            rng = np.random.default_rng(stream_seed)
            order = rng.permutation(len(base_queries))
            shuffled_stream = [base_queries[int(i)] for i in order]

            idx_cloud = SemanticIndex(tmp_dir / f"cloud_{stream_seed}.db", embedder)
            idx_exact = ExactHashIndex()
            idx_margin = SemanticIndex(tmp_dir / f"margin_{stream_seed}.db", embedder)
            idx_local = SemanticIndex(tmp_dir / f"local_{stream_seed}.db", embedder)
            idx_cost_matched = SemanticIndex(tmp_dir / f"cm_{stream_seed}.db", embedder)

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
                    t2_ctrl, q_text, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2 = _t2_cost_usd(p2.input_tokens, p2.output_tokens, cfg.pricing, cfg.llm.model)
                t_s = time.perf_counter()
                score_pool(pool, p2.weights, "weighted_sum")
                s_ms = (time.perf_counter() - t_s) * 1000.0
                _record("agent_full_t2", pass_kind, q_kind, task, pool, pool_seed, stream_seed, p2.weights, "llm", p2.latency_ms + s_ms, 0.0, c2, p2.fallback_triggered)

                # 2. Direct-regression OOD ablation (no archetypes)
                p2_dir = t2_cache.predict(
                    t2_direct_ctrl, q_text, pool, cfg.llm.provider, cfg.llm.model,
                    "DirectWeightReasoner_NoArchetypes", s_hash, cfg.llm.temperature, strategy_override="weighted_sum",
                )
                c2_dir = _t2_cost_usd(p2_dir.input_tokens, p2_dir.output_tokens, cfg.pricing, cfg.llm.model)
                _record("direct_weight_ood_ablation", pass_kind, q_kind, task, pool, pool_seed, stream_seed, p2_dir.weights, "llm", p2_dir.latency_ms, 0.0, c2_dir, p2_dir.fallback_triggered)

                # 3. SupervisedWeightRegressor (Ridge on Train embeddings)
                t_sup = time.perf_counter()
                w_sup, _ = t1_supervised.predict(q_text)
                sup_ms = (time.perf_counter() - t_sup) * 1000.0
                _record("supervised_ridge_t1", pass_kind, q_kind, task, pool, pool_seed, stream_seed, w_sup, "tier1_supervised", sup_ms, 0.0, 0.0, False)

                # 4. NonDecoupledLLMCascade (small -> large LLM)
                nd_res = non_decoupled.decide(q_text, pool, strategy_override="weighted_sum")
                c_nd = (
                    _t2_cost_usd(nd_res.small_prompt_tokens, nd_res.small_completion_tokens, cfg.pricing, small_model_name)
                    + _t2_cost_usd(nd_res.large_prompt_tokens, nd_res.large_completion_tokens, cfg.pricing, cfg.llm.model)
                )
                _record("non_decoupled_llm_cascade", pass_kind, q_kind, task, pool, pool_seed, stream_seed, nd_res.weights, nd_res.tier, nd_res.latency_seconds * 1000.0, 0.0, c_nd, nd_res.fallback_triggered)

                # 5. Cascade variants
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
                        strategy_override="weighted_sum",
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=cfg.llm.model,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label=t1_lbl,
                        allow_write_back=True,
                    )
                    _record_cascade_dec(m_name, pass_kind, q_kind, task, pool, pool_seed, stream_seed, dec, has_t1_c)

        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = runs_dir / "stage4_cloud_iaas_test.csv"
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)

        methods = (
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
        print(f"\n=== Stage 4 Test Split ({n_stream_seeds} stream seeds, tau_T0*={tau_t0}, tau_T1*={tau_t1}, tau_cm={tau_cost_matched}) ===")
        pw_rows = []
        hv_summary: Dict[str, float] = {}
        regret_vec_summary: Dict[str, Dict[str, float]] = {}
        for method in methods:
            method_df = df[df["method"] == method]
            pts = np.array([[
                float(method_df["regret"].mean()),
                float(method_df["total_cost_usd"].mean() * 1000.0),
                float(method_df["latency_ms"].median()),
            ]])
            hv_summary[method] = pareto_hypervolume(pts, nadir=DEFAULT_LOCKED_NADIR)
            regret_vec_summary[method] = compute_regret_vector(
                quality_regret=float(method_df["regret"].mean()),
                cost_usd_per_1k=float(method_df["total_cost_usd"].mean() * 1000.0),
                oracle_cost_usd_per_1k=0.0,
                latency_ms=float(method_df["latency_ms"].median()),
                sla_latency_ms=DEFAULT_LOCKED_NADIR[2],
                escalation_regret=float((method_df["tier_used"].isin(["llm", "large_llm"])).mean()),
                cache_poison_regret=float(method_df["write_back_poison"].mean()),
            )
            for pk in ("cold", "warm"):
                sub = method_df[method_df["pass_kind"] == pk]
                if len(sub) == 0:
                    continue
                hits = sub[sub["tier_used"] == "index"]
                poison = float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0
                t0_hit_pct = float((sub["tier_used"] == "index").mean() * 100.0)
                pw_rows.append([
                    method, pk, len(sub),
                    f"{t0_hit_pct:.1f}%",
                    f"{(sub['tier_used'].isin(['llm', 'large_llm'])).mean() * 100.0:.1f}%",
                    f"{sub['latency_ms'].median():.1f}",
                    f"${sub['total_cost_usd'].mean() * 1000.0:.4f}",
                    f"{sub['regret'].mean():.4f}",
                    f"{poison:.2f}%",
                ])
        print(tabulate(pw_rows, headers=["method", "pass", "n", "t0_hit%", "t2_esc%", "lat_p50_ms", "cost_per_1k", "regret", "poison%"], tablefmt="github"))

        # Family-clustered Wilcoxon + Holm-Bonferroni + Cliff's delta vs cascade_full_t0_t1_t2
        ours_fam = df[df["method"] == "cascade_full_t0_t1_t2"].groupby("family_id")["regret"].mean()
        baselines = [m for m in methods if m != "cascade_full_t0_t1_t2"]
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
        for m in methods:
            sub_m = df[df["method"] == m]
            fb_summary[m] = {
                "n_queries": int(len(sub_m)),
                "n_fallbacks": int(sub_m["fallback_triggered"].sum()),
                "fallback_rate": float(sub_m["fallback_triggered"].mean()) if len(sub_m) else 0.0,
            }

        summary_payload = {
            "n_stream_seeds": n_stream_seeds,
            "locked_nadir": list(DEFAULT_LOCKED_NADIR),
            "pareto_hypervolume": hv_summary,
            "regret_vectors": regret_vec_summary,
            "family_clustered_significance": sig_records,
            "fallback_summary": fb_summary,
        }
        summary_out = runs_dir / "stage4_summary.json"
        summary_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        # Export No Query Left Untouched table
        regimes: Dict[str, pd.DataFrame] = {
            "Stable (Cold)": df[df["pass_kind"] == "cold"],
            "Stable (Warm)": df[df["pass_kind"] == "warm"],
            "OOD Hard": df[df["is_ood"] == True],  # noqa: E712
        }
        t_out_dir = runs_dir if args.dry_run else Path(args.tables_dir)
        export_no_query_untouched_table(regimes, t_out_dir)

        iso_x = np.asarray(locked.get("iso_x_thresholds", []), dtype=float)
        iso_y = np.asarray(locked.get("iso_y_thresholds", []), dtype=float)
        if len(iso_x) >= 2 and len(iso_x) == len(iso_y):
            test_confs: List[float] = []
            test_errs: List[float] = []
            for pool in test_pools:
                for _, q_text, task in base_queries:
                    p1_cal = t1_cache.predict(t1_cloud, q_text, attrs, tool_menu, s_hash)
                    sc_cal = score_pool(pool, p1_cal.weights, "weighted_sum")
                    reg_cal = regret(pool.df, sc_cal, task.weights, attrs)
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
                    strategy_override="weighted_sum",
                    schema_hash_str=s_hash,
                    llm_provider=cfg.llm.provider,
                    llm_model=cfg.llm.model,
                    reasoner_mode="DirectWeightReasoner",
                    llm_temperature=cfg.llm.temperature,
                    tier1_label="decision",
                    allow_write_back=True,
                )
        para_queries = [(qk, qt, t) for qk, qt, t in base_queries if qk == "paraphrased"]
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
                            "is_ood": bool(task.is_ood),
                            "family_id": str(task.family_id or task.task_key),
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
                            "fallback_triggered": int(dec_p.fallback_triggered),
                            "valid_weights": bool(_is_valid_simplex(dec_p.weights, attrs)),
                            "is_synthetic_data": False,
                        }
                    )
        para_df = pd.DataFrame(para_rows)
        para_out = runs_dir / "stage4_cloud_iaas_paraphrase_ablation.csv"
        para_df.to_csv(para_out, index=False)
        print(f"\nSaved: {out_path}, {summary_out}, {para_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
