#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from tabulate import tabulate

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from _dry_run import DryRunEmbedder
from scripts.config import load_config
from scripts.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from scripts.data.tasks import (
    CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS,
    CLOUD_IAAS_TASKS,
    get_cloud_iaas_lookup_weights,
)
from scripts.eval.metrics import ndcg_at_k, regret, weight_cosine_similarity, weight_mae
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.tier0_index import SentenceTransformerEmbedder
from scripts.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES, LocalEmbeddingTier1
from scripts.tiers.memory import summarize_pool
from scripts.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool


def _kendall_tau_top_k(scores_a: pd.Series, scores_b: pd.Series, k: int = 10) -> float:
    top_ids = list(scores_b.sort_values(ascending=False).index[:k])
    ranks_a = scores_a.rank(ascending=False, method="average").loc[top_ids].to_numpy(dtype=float)
    ranks_b = scores_b.rank(ascending=False, method="average").loc[top_ids].to_numpy(dtype=float)
    tau, _ = kendalltau(ranks_a, ranks_b)
    return 0.0 if np.isnan(tau) else float(tau)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1 zero-API baselines and MCDM gate on cloud_iaas.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.temperature is None:
        args.temperature = cfg.cloud_iaas.baselines_temperature
    n_pools = args.n_pools if args.n_pools is not None else (2 if args.dry_run else cfg.cloud_iaas.n_pools)
    pool_size = args.pool_size if args.pool_size is not None else cfg.cloud_iaas.pool_size
    base_seed = cfg.cloud_iaas.seed

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 1 diagnostics on synthetic data")

    pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(n_pools)
    ]

    embedder = DryRunEmbedder() if args.dry_run else SentenceTransformerEmbedder(cfg.cascade.embedder_model)
    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    embed_nearest = LocalEmbeddingTier1(embedder=embedder, archetypes=archetypes, mode="nearest")
    embed_softmax = LocalEmbeddingTier1(
        embedder=embedder, archetypes=archetypes, mode="softmax_mix", temperature=args.temperature
    )
    embed_nearest.warmup()
    embed_softmax.warmup()

    for strat in ("weighted_sum", "topsis", "skyline_then_topsis"):
        score_pool(pools[0], CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS, strat)

    baseline_rows: List[Dict[str, Any]] = []
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)

    for task in CLOUD_IAAS_TASKS:
        for pool_idx, pool in enumerate(pools):
            pool_seed = base_seed + pool_idx
            for method in ("global_fixed", "lookup_table", "local_embed_nearest", "local_embed_softmax"):
                t0 = time.perf_counter()
                max_sim = float("nan")
                margin = float("nan")
                if method == "global_fixed":
                    w = dict(CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS)
                elif method == "lookup_table":
                    w = get_cloud_iaas_lookup_weights(task.description)
                elif method == "local_embed_nearest":
                    prop = embed_nearest.predict_intent(task.description, attrs, tool_menu)
                    w = prop.weights
                    max_sim = prop.per_query_confidences["max_sim"]
                    margin = prop.per_query_confidences["margin"]
                else:
                    prop = embed_softmax.predict_intent(task.description, attrs, tool_menu)
                    w = prop.weights
                    max_sim = prop.per_query_confidences["max_sim"]
                    margin = prop.per_query_confidences["margin"]

                scores = score_pool(pool, w, "weighted_sum")
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                reg = regret(pool.df, scores, task.weights, attrs)
                ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
                cos_sim = weight_cosine_similarity(w, task.weights, attrs)
                mae = float(np.mean(list(weight_mae(w, task.weights, attrs).values())))
                baseline_rows.append(
                    {
                        "task_key": task.task_key,
                        "tier": task.tier,
                        "pool_seed": pool_seed,
                        "method": method,
                        "regret": reg,
                        "top1_hit": int(reg <= cfg.eval.top1_hit_regret_tol),
                        "ndcg_at_5": ndcg5,
                        "weight_cosine_sim": cos_sim,
                        "weight_mae": mae,
                        "latency_ms": elapsed_ms,
                        "max_sim": max_sim,
                        "margin": margin,
                    }
                )

    runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    b_df = pd.DataFrame(baseline_rows)
    b_out = runs_dir / "stage1_cloud_iaas_baselines.csv"
    b_df.to_csv(b_out, index=False)

    b_summary = []
    for (tier, method), grp in b_df.groupby(["tier", "method"], sort=False):
        b_summary.append(
            [
                tier,
                method,
                len(grp),
                f"{grp['regret'].mean():.4f}",
                f"{grp['top1_hit'].mean():.4f}",
                f"{grp['ndcg_at_5'].mean():.4f}",
                f"{grp['weight_cosine_sim'].mean():.4f}",
                f"{grp['weight_mae'].mean():.4f}",
                f"{grp['latency_ms'].median():.3f}",
                f"{grp['max_sim'].mean():.4f}" if grp["max_sim"].notna().any() else "-",
                f"{grp['margin'].mean():.4f}" if grp["margin"].notna().any() else "-",
            ]
        )

    print("\n=== Stage 1: Zero-Cost Baseline Comparison (cloud_iaas) ===")
    print(
        tabulate(
            b_summary,
            headers=[
                "tier", "method", "n", "regret", "top1_hit", "ndcg@5",
                "w_cos_sim", "w_mae", "lat_p50_ms", "mean_max_sim", "mean_margin",
            ],
            tablefmt="github",
        )
    )

    pool_stats = [summarize_pool(p) for p in pools]
    gate_rows: List[Dict[str, Any]] = []
    for task in CLOUD_IAAS_TASKS:
        for pool_idx, pool in enumerate(pools):
            pool_seed = base_seed + pool_idx
            perc = pool_stats[pool_idx]
            ws_scores = score_pool(pool, task.weights, "weighted_sum")
            ws_top1 = ws_scores.sort_values(ascending=False).index[0]
            for strat in cfg.agent.tool_menu:
                t0 = time.perf_counter()
                scores = score_pool(pool, task.weights, strat)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                top1 = scores.sort_values(ascending=False).index[0]
                gate_rows.append(
                    {
                        "task_key": task.task_key,
                        "tier": task.tier,
                        "pool_seed": pool_seed,
                        "strategy": strat,
                        "regret_vs_ws_oracle": regret(pool.df, scores, task.weights, attrs),
                        "top1_agreement_with_ws": int(top1 == ws_top1),
                        "kendall_tau_top10": _kendall_tau_top_k(scores, ws_scores, k=10),
                        "latency_ms": elapsed_ms,
                        "outlier_fraction": perc.outlier_fraction,
                        "conflict_score": perc.conflict_score,
                    }
                )

    g_df = pd.DataFrame(gate_rows)
    g_out = runs_dir / "stage1_mcdm_gate.csv"
    g_df.to_csv(g_out, index=False)

    g_summary = []
    med_outlier = float(g_df["outlier_fraction"].median())
    for strat, grp in g_df.groupby("strategy", sort=False):
        hi_out = grp[grp["outlier_fraction"] >= med_outlier]["regret_vs_ws_oracle"].mean()
        lo_out = grp[grp["outlier_fraction"] < med_outlier]["regret_vs_ws_oracle"].mean()
        g_summary.append(
            [
                strat,
                len(grp),
                f"{grp['regret_vs_ws_oracle'].mean():.4f}",
                f"{grp['top1_agreement_with_ws'].mean():.4f}",
                f"{grp['kendall_tau_top10'].mean():.4f}",
                f"{grp['latency_ms'].median():.3f}",
                f"{lo_out:.4f}",
                f"{hi_out:.4f}",
            ]
        )

    print("\n=== Stage 1: MCDM Strategy Gate (Oracle Weights on cloud_iaas) ===")
    print(
        tabulate(
            g_summary,
            headers=[
                "strategy", "n", "regret_vs_ws", "top1_agree_ws",
                "kendall_tau_top10", "lat_p50_ms", "low_outlier_regret", "high_outlier_regret",
            ],
            tablefmt="github",
        )
    )
    print(f"\nSaved: {b_out} and {g_out}")

    ablation_rows: List[Dict[str, Any]] = []
    emb_models = ["dry_run_embedder"] if args.dry_run else list(cfg.cascade.ablation_embedder_models)
    for emb_model in emb_models:
        emb = embedder if args.dry_run or emb_model == cfg.cascade.embedder_model else SentenceTransformerEmbedder(emb_model)
        emb.warmup()
        t_nearest = LocalEmbeddingTier1(embedder=emb, archetypes=archetypes, mode="nearest")
        t_softmax = LocalEmbeddingTier1(embedder=emb, archetypes=archetypes, mode="softmax_mix", temperature=args.temperature)
        t_nearest.warmup()
        t_softmax.warmup()
        for task in CLOUD_IAAS_TASKS:
            for pool_idx, pool in enumerate(pools):
                pool_seed = base_seed + pool_idx
                for method_name, model_inst in (("local_embed_nearest", t_nearest), ("local_embed_softmax", t_softmax)):
                    t0 = time.perf_counter()
                    prop = model_inst.predict_intent(task.description, attrs, tool_menu)
                    scores = score_pool(pool, prop.weights, "weighted_sum")
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    reg = regret(pool.df, scores, task.weights, attrs)
                    ablation_rows.append(
                        {
                            "embedder_model": emb_model,
                            "task_key": task.task_key,
                            "tier": task.tier,
                            "pool_seed": pool_seed,
                            "method": method_name,
                            "regret": reg,
                            "top1_hit": int(reg <= cfg.eval.top1_hit_regret_tol),
                            "ndcg_at_5": ndcg_at_k(pool.df, scores, task.weights, attrs, k=5),
                            "weight_cosine_sim": weight_cosine_similarity(prop.weights, task.weights, attrs),
                            "weight_mae": float(np.mean(list(weight_mae(prop.weights, task.weights, attrs).values()))),
                            "latency_ms": elapsed_ms,
                            "max_sim": prop.per_query_confidences["max_sim"],
                            "margin": prop.per_query_confidences["margin"],
                            "is_synthetic_data": False,
                        }
                    )

    abl_df = pd.DataFrame(ablation_rows)
    abl_out = runs_dir / "stage1_cloud_iaas_embedder_ablation.csv"
    abl_df.to_csv(abl_out, index=False)
    print(f"Saved: {abl_out} ({len(abl_df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
