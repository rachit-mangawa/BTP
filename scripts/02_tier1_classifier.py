#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tabulate import tabulate

from cascade_qos.config import load_config
from cascade_qos.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from cascade_qos.data.tasks import CLOUD_IAAS_TASKS
from cascade_qos.eval.metrics import ndcg_at_k, regret, weight_cosine_similarity, weight_mae
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES
from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Pure GeminiDecisionModel on cloud_iaas.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--cache-path", default="results/cache/tier1_decision_cache.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_pools = args.n_pools if args.n_pools is not None else cfg.cloud_iaas.n_pools
    pool_size = args.pool_size if args.pool_size is not None else cfg.cloud_iaas.pool_size
    base_seed = cfg.cloud_iaas.seed

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 2 on synthetic data")

    pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(n_pools)
    ]

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)

    rl = RateLimiter(cfg.rate_limit.tier1_min_interval_s)
    model = GeminiDecisionModel(
        model_id=cfg.cascade.gemini_decision_model,
        api_version=cfg.cascade.gemini_decision_api_version,
        api_key_env=cfg.cascade.gemini_decision_api_key_env,
        mode="choice",
        confidence_agg="mean",
        qos_archetypes=archetypes,
        rate_limiter=rl,
        max_retries=cfg.rate_limit.max_retries,
        backoff_base_s=cfg.rate_limit.backoff_base_s,
        backoff_max_s=cfg.rate_limit.backoff_max_s,
    )
    cache = Tier1DecisionCache(args.cache_path)
    t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

    score_pool(pools[0], {c: 1.0 / len(attrs) for c in attrs}, "weighted_sum")

    rows: List[Dict[str, Any]] = []
    for task in CLOUD_IAAS_TASKS:
        pred = cache.predict(model, task.description, attrs, tool_menu, s_hash)
        for pool_idx, pool in enumerate(pools):
            pool_seed = base_seed + pool_idx
            scores = score_pool(pool, pred.weights, "weighted_sum")
            reg = regret(pool.df, scores, task.weights, attrs)
            ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
            cos_sim = weight_cosine_similarity(pred.weights, task.weights, attrs)
            mae = float(np.mean(list(weight_mae(pred.weights, task.weights, attrs).values())))
            rows.append(
                {
                    "difficulty": task.tier,
                    "task_key": task.task_key,
                    "pool_seed": pool_seed,
                    "regret": reg,
                    "top1_hit": int(reg <= 1e-9),
                    "ndcg@5": ndcg5,
                    "w_cos_sim": cos_sim,
                    "w_mae": mae,
                    "confidence": pred.confidence,
                    "latency_ms": pred.latency_ms,
                    "t1_cost_usd": t1_unit_cost,
                    "is_synthetic_data": False,
                }
            )

    runs_dir = Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / "stage2_cloud_iaas_decision_only.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    summary = []
    for diff in ("easy", "medium", "hard"):
        grp = df[df["difficulty"] == diff]
        summary.append(
            [
                diff,
                len(grp),
                f"{grp['regret'].mean():.4f}",
                f"{grp['top1_hit'].mean():.4f}",
                f"{grp['ndcg@5'].mean():.4f}",
                f"{grp['w_cos_sim'].mean():.4f}",
                f"{grp['w_mae'].mean():.4f}",
                f"{grp['confidence'].mean():.4f}",
                f"{grp['latency_ms'].median():.1f}",
                f"${grp['t1_cost_usd'].sum():.4f}",
            ]
        )

    print("\n=== Stage 2: Pure Decision Model (cloud_iaas) ===")
    print(
        tabulate(
            summary,
            headers=[
                "difficulty", "n", "regret", "top1_hit", "ndcg@5",
                "w_cos_sim", "w_mae", "mean_conf", "lat_p50_ms", "total_t1_cost",
            ],
            tablefmt="github",
        )
    )
    print(f"\nSaved: {out_path} (synthetic_rows={int(df['is_synthetic_data'].sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
