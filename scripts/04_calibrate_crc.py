#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from tabulate import tabulate

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from _dry_run import DryRunEmbedder, DryRunSystem1
from _common import build_t1_cloud_model, load_validated_cloud_iaas_pools, t2_cost_usd
from scripts.config import load_config
from scripts.data.tasks import CLOUD_IAAS_SPLITS, CLOUD_IAAS_TASK_PROFILE_BY_KEY
from scripts.eval.metrics import (
    binary_expected_calibration_error,
    brier_score,
    crc_threshold_raw,
    regret,
    warm_t0_hit_rate,
    weight_mae,
)
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.cascade import CascadeController, compute_pool_perception, select_mcdm_strategy
from scripts.tiers.tier0_index import SemanticIndex, SentenceTransformerEmbedder
from scripts.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from scripts.tiers.backends import MockBackend, build_backend_from_config
from scripts.tiers.reasoners import AgentController, DirectWeightReasoner
from scripts.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1
from scripts.tiers.tier2_cache import Tier2LLMCache
from scripts.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS


class _CachedEmbedder:
    """In-memory memoizing wrapper around an Embedder for fast grid search."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self._cache: Dict[str, np.ndarray] = {}

    def warmup(self) -> None:
        if hasattr(self._inner, "warmup"):
            self._inner.warmup()

    def embed(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = np.asarray(self._inner.embed(text), dtype=np.float32)
        return self._cache[text]

def _task_queries(tasks: Sequence[Any]) -> List[Tuple[str, str, Any]]:
    queries: List[Tuple[str, str, Any]] = []
    for task in tasks:
        queries.append(("exact", task.description, task))
        for p_text in task.paraphrases:
            queries.append(("paraphrased", p_text, task))
    return queries


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Calibration-Split Tuning (first 10 pools).")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--t1-cache", default=None)
    parser.add_argument("--t2-cache", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    base_seed = cfg.cloud_iaas.seed
    pool_size = cfg.cloud_iaas.pool_size
    n_pools = args.n_pools if args.n_pools is not None else (
        cfg.calibration.dry_run_n_pools if args.dry_run else cfg.calibration.n_pools
    )
    t1_cache_path = args.t1_cache or cfg.paths.t1_cache_path
    t2_cache_path = args.t2_cache or cfg.paths.t2_cache_path

    _, cal_pools = load_validated_cloud_iaas_pools(
        cfg.paths.data_dir,
        pool_size=pool_size,
        base_seed=base_seed,
        n_pools=n_pools,
        seed_offset=cfg.calibration.seed_offset,
        caller_name="Stage 4 tuning",
    )

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)
    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            embedder = _CachedEmbedder(DryRunEmbedder())
            t1_model: Any = DryRunSystem1(confidence=0.75)
            t1_model.model_id = "dry_run_t1"
            t1_model.mode = "choice"
            w_eq = {c: 1.0 / len(attrs) for c in attrs}
            t2_backend: Any = MockBackend(
                fixed_response=json.dumps({"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run"})
            )
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
            t2_cache = Tier2LLMCache(tmp_dir / "t2_cache.jsonl")
            train_tasks = CLOUD_IAAS_SPLITS["train"][:5]
            cal_tasks = CLOUD_IAAS_SPLITS["cal"]
            tau_t0_grid = list(cfg.calibration.tau_t0_grid)[:2]
            tau_esc_grid = list(cfg.calibration.dry_run_tau_esc_grid)
            tau_write_grid = list(cfg.calibration.dry_run_tau_write_grid)
            tau_margin_grid = list(cfg.calibration.tau_margin_grid)[:2]
        else:
            raw_embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            raw_embedder.warmup()
            embedder = _CachedEmbedder(raw_embedder)
            t1_model = build_t1_cloud_model(cfg, archetypes)
            t1_cache = Tier1DecisionCache(t1_cache_path)
            t2_backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            t2_cache = Tier2LLMCache(t2_cache_path)
            train_tasks = CLOUD_IAAS_SPLITS["train"]
            cal_tasks = CLOUD_IAAS_SPLITS["cal"]
            tau_t0_grid = list(cfg.calibration.tau_t0_grid)
            tau_esc_grid = list(cfg.calibration.tau_esc_grid)
            tau_write_grid = list(cfg.calibration.tau_write_grid)
            tau_margin_grid = list(cfg.calibration.tau_margin_grid)

        t2_ctrl = AgentController(
            backend=t2_backend,
            attribute_cols=attrs,
            memory_path=tmp_dir / "memory.jsonl" if args.dry_run else cfg.cloud_iaas.cloud_iaas_memory_path,
            tool_menu=tool_menu,
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
        )

        t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0
        for strat in ("weighted_sum", "topsis", "skyline_then_topsis"):
            score_pool(cal_pools[0], {c: 1.0 / len(attrs) for c in attrs}, strat)
        pool_perceptions = [compute_pool_perception(p) for p in cal_pools]

        # Pre-fetch/cache all unique queries for Train (T1 + T2) and Calibration (T1 only)
        train_queries = _task_queries(train_tasks)
        cal_queries = _task_queries(cal_tasks)

        print(f"[04] Pre-fetching Tier 1/2 for {len(train_queries)} train + {len(cal_queries)} cal queries...", flush=True)
        t1_preds: Dict[str, Any] = {}
        t2_preds: Dict[str, Any] = {}
        for idx_q, (_, q_text, _) in enumerate(train_queries, 1):
            embedder.embed(q_text)
            if q_text not in t1_preds:
                t1_preds[q_text] = t1_cache.predict(t1_model, q_text, attrs, tool_menu, s_hash)
            if q_text not in t2_preds:
                t2_preds[q_text] = t2_cache.predict(
                    t2_ctrl,
                    q_text,
                    cal_pools[0],
                    cfg.llm.provider,
                    cfg.llm.model,
                    "DirectWeightReasoner",
                    s_hash,
                    cfg.llm.temperature,
                    strategy_override=None,
                )
            if idx_q % 15 == 0 or idx_q == len(train_queries):
                print(f"[04] Train prefetch: {idx_q}/{len(train_queries)}", flush=True)
        for idx_q, (_, q_text, _) in enumerate(cal_queries, 1):
            if q_text not in t1_preds:
                t1_preds[q_text] = t1_cache.predict(t1_model, q_text, attrs, tool_menu, s_hash)
            if idx_q % 30 == 0 or idx_q == len(cal_queries):
                print(f"[04] Cal prefetch: {idx_q}/{len(cal_queries)}", flush=True)

        # Precompute per-(query, pool) regret/w_mae on Train for T2 CRC diagnostics
        t2_eval: Dict[Tuple[str, int], Tuple[float, float]] = {}
        for _, q_text, task in train_queries:
            p2 = t2_preds[q_text]
            mae2 = float(np.mean(list(weight_mae(p2.weights, task.weights, attrs).values())))
            for pool_idx, pool in enumerate(cal_pools):
                s2 = score_pool(pool, p2.weights, select_mcdm_strategy(p2.strategy, pool_perceptions[pool_idx]))
                t2_eval[(q_text, pool_idx)] = (regret(pool.df, s2, task.weights, attrs), mae2)

        # Family-level raw-score 1D CRC on CLOUD_IAAS_SPLITS["cal"] (n=50 unique families)
        cal_family_confs: List[float] = []
        cal_family_losses: List[float] = []
        cal_confs_list: List[float] = []
        cal_errs_list: List[float] = []
        for task in cal_tasks:
            task_qs = [task.description, *task.paraphrases]
            fam_confs: List[float] = []
            fam_pool_errs: List[float] = []
            for q_text in task_qs:
                p1 = t1_preds[q_text]
                fam_confs.append(float(p1.confidence))
                for pool_idx, pool in enumerate(cal_pools):
                    s1 = score_pool(pool, p1.weights, select_mcdm_strategy(p1.strategy, pool_perceptions[pool_idx]))
                    reg1 = regret(pool.df, s1, task.weights, attrs)
                    err = 1.0 if reg1 > cfg.eval.write_back_poison_regret_threshold else 0.0
                    fam_pool_errs.append(err)
                    cal_confs_list.append(float(p1.confidence))
                    cal_errs_list.append(err)
            cal_family_confs.append(float(np.mean(fam_confs)))
            cal_family_losses.append(float(np.mean(fam_pool_errs)))

        cal_confs = np.asarray(cal_confs_list, dtype=float)
        cal_errs = np.asarray(cal_errs_list, dtype=float)
        iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
        p_err_post = np.clip(iso.fit_transform(cal_confs, cal_errs), 0.0, 1.0)
        p_err_pre = np.clip(1.0 - cal_confs, 0.0, 1.0)
        pre_ece = binary_expected_calibration_error(p_err_pre, cal_errs)
        post_ece = binary_expected_calibration_error(p_err_post, cal_errs)
        pre_brier = brier_score(p_err_pre, cal_errs)
        post_brier = brier_score(p_err_post, cal_errs)
        # Skip isotonic regression for tau_write: bind CRC on raw family-level Tier 1 scores
        tau_write_crc_001 = crc_threshold_raw(cal_family_confs, cal_family_losses, alpha=0.01)
        tau_write_crc_002 = crc_threshold_raw(cal_family_confs, cal_family_losses, alpha=0.02)
        tau_write_crc_005 = crc_threshold_raw(cal_family_confs, cal_family_losses, alpha=0.05)

        # Tune tau_esc (tau_t1) and tau_t0 strictly on CLOUD_IAAS_SPLITS["train"] via K-fold CV
        n_folds = min(5, len(train_tasks))
        train_folds = [train_tasks[i::n_folds] for i in range(n_folds)]

        grid_rows: List[Dict[str, Any]] = []
        idx_db_path = tmp_dir / "grid_idx.db"

        def _eval_train_cv_point(policy: str, tau_t0: float, tau_esc: float, tau_write: float) -> Dict[str, Any]:
            t2_esc_errs = [
                1.0 if t2_eval[(q_text, p_i)][0] > cfg.eval.write_back_poison_regret_threshold else 0.0
                for p_i in range(len(cal_pools))
                for _, q_text, _ in train_queries
                if t1_preds[q_text].confidence < tau_esc
            ]
            t2_crc_risk = ((sum(t2_esc_errs) + 1.0) / (len(t2_esc_errs) + 1.0)) if t2_esc_errs else 1.0
            allow_t2_wb = bool(cfg.cascade.allow_tier2_write_back)

            fold_cold_esc: List[float] = []
            fold_warm_t0_hit: List[float] = []
            fold_poison: List[float] = []
            fold_hard_reg: List[float] = []
            fold_hard_mae: List[float] = []
            fold_overall_reg: List[float] = []
            fold_overall_mae: List[float] = []
            fold_cost_1k: List[float] = []
            fold_cold_cost_1k: List[float] = []
            fold_warm_lat_p50: List[float] = []

            for fold_tasks in train_folds:
                fold_queries = _task_queries(fold_tasks)
                if idx_db_path.exists():
                    idx_db_path.unlink()
                ctrl = CascadeController(
                    agent_controller=t2_ctrl,
                    semantic_index=SemanticIndex(idx_db_path, embedder),
                    system1_model=t1_model,
                    similarity_threshold=tau_t0,
                    confidence_threshold=tau_esc,
                    write_back_tier1=True,
                    write_back_confidence_threshold=(0.0 if policy == "ungated" else tau_write),
                    allow_tier2_write_back=allow_t2_wb,
                )
                cold_t2_calls = 0
                cold_regs, cold_maes, cold_costs = [], [], []
                hard_regs, hard_maes = [], []

                for pool_idx, pool in enumerate(cal_pools):
                    for task in fold_tasks:
                        q_text = task.description
                        dec = ctrl.decide_with_caches(
                            q_text,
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
                            allow_write_back=(pool_idx == len(cal_pools) - 1),
                        )
                        reg = regret(pool.df, dec.ranking, task.weights, attrs)
                        mae = float(np.mean(list(weight_mae(dec.weights, task.weights, attrs).values())))
                        if dec.tier == "index":
                            cost = 0.0
                        elif dec.tier == "decision":
                            cost = t1_unit_cost
                        elif dec.tier == "llm":
                            cold_t2_calls += 1
                            cost = t1_unit_cost + t2_cost_usd(
                                dec.prompt_tokens, dec.completion_tokens, cfg.pricing, cfg.llm.model
                            )
                        else:
                            raise ValueError(f"Unexpected cold-pass tier: {dec.tier!r}")
                        cold_regs.append(reg)
                        cold_maes.append(mae)
                        cold_costs.append(cost)
                        if task.tier == "hard":
                            hard_regs.append(reg)
                            hard_maes.append(mae)

                warm_t0_hits = 0
                warm_poison = 0
                warm_tiers: List[str] = []
                warm_regs, warm_maes, warm_costs, warm_lats = [], [], [], []
                for pool_idx, pool in enumerate(cal_pools):
                    for _, q_text, task in fold_queries:
                        dec = ctrl.decide_with_caches(
                            q_text,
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
                        reg = regret(pool.df, dec.ranking, task.weights, attrs)
                        mae = float(np.mean(list(weight_mae(dec.weights, task.weights, attrs).values())))
                        if dec.tier == "index":
                            cost = 0.0
                            warm_t0_hits += 1
                            if reg > cfg.eval.write_back_poison_regret_threshold:
                                warm_poison += 1
                        elif dec.tier == "decision":
                            cost = t1_unit_cost
                        else:
                            cost = t1_unit_cost + t2_cost_usd(
                                dec.prompt_tokens, dec.completion_tokens, cfg.pricing, cfg.llm.model
                            )
                        warm_tiers.append(dec.tier)
                        warm_regs.append(reg)
                        warm_maes.append(mae)
                        warm_costs.append(cost)
                        warm_lats.append(dec.latency_seconds * 1000.0)
                        if task.tier == "hard":
                            hard_regs.append(reg)
                            hard_maes.append(mae)

                all_costs = cold_costs + warm_costs
                all_regs = cold_regs + warm_regs
                all_maes = cold_maes + warm_maes
                pass_kinds = ["cold"] * len(cold_regs) + ["warm"] * len(warm_regs)
                all_tiers = ["other"] * len(cold_regs) + warm_tiers
                fold_cold_esc.append(cold_t2_calls / len(cold_regs))
                fold_warm_t0_hit.append(warm_t0_hit_rate(all_tiers, pass_kinds))
                fold_poison.append((warm_poison / warm_t0_hits) if warm_t0_hits > 0 else 0.0)
                fold_hard_reg.append(float(np.mean(hard_regs)) if hard_regs else float(np.mean(all_regs)))
                fold_hard_mae.append(float(np.mean(hard_maes)) if hard_maes else float(np.mean(all_maes)))
                fold_overall_reg.append(float(np.mean(all_regs)))
                fold_overall_mae.append(float(np.mean(all_maes)))
                fold_cost_1k.append(float(np.mean(all_costs) * 1000.0))
                fold_cold_cost_1k.append(float(np.mean(cold_costs) * 1000.0))
                fold_warm_lat_p50.append(float(np.median(warm_lats)))

            return {
                "write_back_policy": policy,
                "tau_t0": tau_t0,
                "tau_t1": tau_esc,
                "tau_write": tau_write,
                "cold_t2_escalation_rate": float(np.mean(fold_cold_esc)),
                "warm_t0_hit_rate": float(np.mean(fold_warm_t0_hit)),
                "write_back_poison_rate": float(np.mean(fold_poison)),
                "hard_regret": float(np.mean(fold_hard_reg)),
                "hard_w_mae": float(np.mean(fold_hard_mae)),
                "overall_regret": float(np.mean(fold_overall_reg)),
                "overall_w_mae": float(np.mean(fold_overall_mae)),
                "cost_per_1k_usd": float(np.mean(fold_cost_1k)),
                "cold_cost_per_1k_usd": float(np.mean(fold_cold_cost_1k)),
                "warm_lat_p50_ms": float(np.mean(fold_warm_lat_p50)),
                "pre_ece": pre_ece,
                "post_ece": post_ece,
                "pre_brier": pre_brier,
                "post_brier": post_brier,
                "tau_write_crc_001": tau_write_crc_001,
                "tau_write_crc_002": tau_write_crc_002,
                "tau_write_crc_005": tau_write_crc_005,
                "t2_crc_risk": t2_crc_risk,
                "allow_tier2_write_back": allow_t2_wb,
                "is_synthetic_data": False,
            }

        print("[04] Running Train-CV grid search...", flush=True)
        for policy in cfg.calibration.policies:
            for tau_t0 in tau_t0_grid:
                for tau_esc in tau_esc_grid:
                    write_grid = [tau_esc] if policy == "ungated" else [tw for tw in tau_write_grid if tw >= tau_esc]
                    if not write_grid:
                        write_grid = [tau_esc]
                    for tau_write in write_grid:
                        grid_rows.append(_eval_train_cv_point(policy, tau_t0, tau_esc, tau_write))
                        if len(grid_rows) % 25 == 0:
                            print(f"[04] Grid points evaluated: {len(grid_rows)}", flush=True)

        grid_df = pd.DataFrame(grid_rows)
        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        grid_out = runs_dir / "calibration_grid.csv"
        grid_df.to_csv(grid_out, index=False)

        gated = grid_df[grid_df["write_back_policy"] == "gated"].copy()
        crc_safe = gated[gated["write_back_poison_rate"] <= cfg.calibration.max_write_back_poison_rate]
        pool_sel = crc_safe if len(crc_safe) > 0 else gated
        t2_cap = float(cfg.calibration.max_t2_escalation_rate)
        t2_safe = pool_sel[pool_sel["cold_t2_escalation_rate"] <= t2_cap]
        if len(t2_safe) > 0:
            best = t2_safe.sort_values(
                by=["hard_regret", "warm_lat_p50_ms", "cost_per_1k_usd", "hard_w_mae"],
                ascending=[True, True, True, True],
            ).iloc[0]
        else:
            best = pool_sel.sort_values(
                by=["cold_t2_escalation_rate", "hard_regret", "warm_lat_p50_ms"],
                ascending=[True, True, True],
            ).iloc[0]

        t1_local = LocalEmbeddingTier1(
            embedder=embedder,
            archetypes=archetypes,
            mode="nearest",
            confidence_signal="margin",
        )
        t1_local.warmup()

        best_tau_t0 = float(best["tau_t0"])
        best_tau_write_grid = float(best["tau_write"])
        target_cost_1k = float(cfg.pricing.tier1_per_1k_calls_usd)
        cm_grid = (
            list(cfg.calibration.dry_run_cost_matched_grid)
            if args.dry_run
            else sorted(set(cfg.calibration.tau_esc_grid) | set(cfg.calibration.cost_matched_tau_extra))
        )
        cm_rows: List[Dict[str, Any]] = []
        existing_cm = gated[(gated["tau_t0"] == best_tau_t0) & (gated["tau_write"] == best_tau_write_grid)]
        existing_by_tau = {round(float(r["tau_t1"]), 4): r.to_dict() for _, r in existing_cm.iterrows()}
        for tau_cm in cm_grid:
            k_tau = round(float(tau_cm), 4)
            if k_tau in existing_by_tau:
                cm_rows.append(existing_by_tau[k_tau])
            else:
                cm_rows.append(_eval_train_cv_point("gated", best_tau_t0, float(tau_cm), best_tau_write_grid))
        cm_df = pd.DataFrame(cm_rows)
        cm_df["cost_gap"] = (cm_df["cost_per_1k_usd"] - target_cost_1k).abs()
        best_cm = cm_df.sort_values(
            by=["cost_gap", "hard_regret", "tau_t1"],
            ascending=[True, True, True],
        ).iloc[0]

        margin_rows: List[Dict[str, Any]] = []
        m_idx_path = tmp_dir / "margin_idx.db"
        for tau_m in tau_margin_grid:
            if m_idx_path.exists():
                m_idx_path.unlink()
            ctrl_m = CascadeController(
                agent_controller=t2_ctrl,
                semantic_index=SemanticIndex(m_idx_path, embedder),
                system1_model=t1_local,
                similarity_threshold=best_tau_t0,
                confidence_threshold=tau_m,
                write_back_tier1=True,
                write_back_confidence_threshold=0.0,
                allow_tier2_write_back=False,
            )
            m_hard_regs: List[float] = []
            m_all_regs: List[float] = []
            m_all_costs: List[float] = []
            for pool_idx, pool in enumerate(cal_pools):
                for task in train_tasks:
                    dec = ctrl_m.decide_with_caches(
                        task.description,
                        pool,
                        t1_cache=None,
                        t2_cache=t2_cache,
                        strategy_override=None,
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=cfg.llm.model,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label="local_embed",
                        allow_write_back=(pool_idx == len(cal_pools) - 1),
                    )
                    reg = regret(pool.df, dec.ranking, task.weights, attrs)
                    cost = (
                        t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg.pricing, cfg.llm.model)
                        if dec.tier == "llm"
                        else 0.0
                    )
                    m_all_regs.append(reg)
                    m_all_costs.append(cost)
                    if task.tier == "hard":
                        m_hard_regs.append(reg)
            for pool_idx, pool in enumerate(cal_pools):
                for _, q_text, task in train_queries:
                    dec = ctrl_m.decide_with_caches(
                        q_text,
                        pool,
                        t1_cache=None,
                        t2_cache=t2_cache,
                        strategy_override=None,
                        schema_hash_str=s_hash,
                        llm_provider=cfg.llm.provider,
                        llm_model=cfg.llm.model,
                        reasoner_mode="DirectWeightReasoner",
                        llm_temperature=cfg.llm.temperature,
                        tier1_label="local_embed",
                        allow_write_back=True,
                    )
                    reg = regret(pool.df, dec.ranking, task.weights, attrs)
                    cost = (
                        t2_cost_usd(dec.prompt_tokens, dec.completion_tokens, cfg.pricing, cfg.llm.model)
                        if dec.tier == "llm"
                        else 0.0
                    )
                    m_all_regs.append(reg)
                    m_all_costs.append(cost)
                    if task.tier == "hard":
                        m_hard_regs.append(reg)
            margin_rows.append(
                {
                    "tau_margin": tau_m,
                    "hard_regret": float(np.mean(m_hard_regs)) if m_hard_regs else float(np.mean(m_all_regs)),
                    "overall_regret": float(np.mean(m_all_regs)),
                    "cost_per_1k_usd": float(np.mean(m_all_costs) * 1000.0),
                }
            )
        best_margin = pd.DataFrame(margin_rows).sort_values(
            by=["hard_regret", "overall_regret", "cost_per_1k_usd", "tau_margin"],
            ascending=[True, True, True, True],
        ).iloc[0]

        locked = {
            "tau_t0_star": float(best["tau_t0"]),
            "tau_t1_star": float(best["tau_t1"]),
            "tau_t1_cost_matched": float(best_cm["tau_t1"]),
            "tau_t1_cost_matched_target_usd_per_1k": float(target_cost_1k),
            "tau_t1_cost_matched_train_cost_per_1k_usd": float(best_cm["cost_per_1k_usd"]),
            "tau_write_star": float(max(tau_write_crc_005, float(best["tau_write"]))),
            "tau_write_grid_star": float(best["tau_write"]),
            "tau_write_crc_alpha_001": float(tau_write_crc_001),
            "tau_write_crc_alpha_002": float(tau_write_crc_002),
            "tau_write_crc_alpha_005": float(tau_write_crc_005),
            "tau_margin_star": float(best_margin["tau_margin"]),
            "n_train_families": int(len(train_tasks)),
            "n_cal_families": int(len(cal_tasks)),
            "n_cv_folds": int(n_folds),
            "iso_x_thresholds": [float(x) for x in iso.X_thresholds_],
            "iso_y_thresholds": [float(y) for y in iso.y_thresholds_],
            "cal_pre_ece": float(pre_ece),
            "cal_post_ece": float(post_ece),
            "cal_pre_brier": float(pre_brier),
            "cal_post_brier": float(post_brier),
            "pre_ece": float(pre_ece),
            "post_ece": float(post_ece),
            "pre_brier": float(pre_brier),
            "post_brier": float(post_brier),
            "write_back_policy": "gated",
            "allow_tier2_write_back": bool(best["allow_tier2_write_back"]),
            "t2_cal_crc_risk": float(best["t2_crc_risk"]),
            "cold_t2_escalation_rate": float(best["cold_t2_escalation_rate"]),
            "warm_t0_hit_rate": float(best["warm_t0_hit_rate"]),
            "write_back_poison_rate": float(best["write_back_poison_rate"]),
            "hard_regret": float(best["hard_regret"]),
            "hard_w_mae": float(best["hard_w_mae"]),
            "cost_per_1k_usd": float(best["cost_per_1k_usd"]),
        }
        locked_out = runs_dir / "locked_params.json"
        locked_out.write_text(json.dumps(locked, indent=2), encoding="utf-8")

        print("\n=== Stage 4 Calibration: Locked Operating Point (Gated) ===")
        print(json.dumps(locked, indent=2))
        print(f"\nSaved: {grid_out} ({len(grid_df)} rows) and {locked_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
