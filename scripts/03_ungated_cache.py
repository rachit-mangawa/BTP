#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tabulate import tabulate

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from _common import build_t1_cloud_model
from _dry_run import DryRunEmbedder, DryRunSystem1
from scripts.config import load_config
from scripts.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from scripts.data.tasks import CLOUD_IAAS_TASKS
from scripts.eval.metrics import ndcg_at_k, regret, weight_cosine_similarity, weight_mae
from scripts.mcdm.dispatch import score_pool
from scripts.tiers.rate_limit import RateLimiter
from scripts.tiers.tier0_index import SemanticIndex, SentenceTransformerEmbedder
from scripts.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from scripts.tiers.tier1_gemini_decision import GeminiDecisionModel
from scripts.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES
from scripts.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS, CandidatePool

CLOUD_IAAS_PARAPHRASES: Dict[str, List[str]] = {
    "iaas_easy_01": [
        "Stateless API fleet and C++ compile farm needing high vCPU core counts at predictable on-demand pricing.",
        "Build workers and stateless microservices prioritizing maximum vCPU threads with reasonable on-demand cost.",
    ],
    "iaas_easy_02": [
        "Production Redis and in-memory SQL cluster requiring large RAM capacity and reliable on-demand uptime.",
        "In-memory caching and SQL tier needing high memory GB with steady on-demand pricing.",
    ],
    "iaas_easy_03": [
        "PyTorch multi-GPU training and transformer serving nodes prioritizing GPU count and host RAM.",
        "Deep learning training and inference cluster needing high GPU count and memory capacity.",
    ],
    "iaas_easy_04": [
        "Fault-tolerant nightly ETL and CI runners optimizing aggressively for lowest spot and on-demand hourly rates.",
        "Preemptible batch ETL and CI jobs minimizing spot and on-demand hourly VM cost.",
    ],
    "iaas_easy_05": [
        "High-throughput reverse proxy and distributed Kafka cluster needing maximum network Gbps bandwidth.",
        "Ingress proxy and Kafka brokers prioritizing high network Gbps throughput.",
    ],
    "iaas_easy_06": [
        "Elasticsearch hot nodes and local ClickHouse analytics needing large local NVMe storage capacity.",
        "Search hot tier and ClickHouse nodes requiring big fast local NVMe storage.",
    ],
    "iaas_easy_07": [
        "CPU-bound Monte Carlo financial risk simulation prioritizing raw vCPU count and steady on-demand cost.",
        "Compute-heavy risk simulation needing maximum vCPU cores at predictable on-demand rates.",
    ],
    "iaas_easy_08": [
        "Preemptible video transcoding pool minimizing spot hourly spend with modest vCPU capacity.",
        "Spot-backed media transcoding workers optimizing for lowest spot hourly price.",
    ],
    "iaas_medium_01": [
        "Parallel Rust and LLVM compilation cluster scaling with virtual CPU threads without spot eviction risk.",
        "Distributed Rust compiler farm needing many vCPU threads and non-preemptible on-demand stability.",
    ],
    "iaas_medium_02": [
        "Holding a 200 GB knowledge graph in physical memory without disk paging for sub-millisecond lookups.",
        "In-RAM 200 GB graph engine avoiding disk swap for sub-millisecond traversals.",
    ],
    "iaas_medium_03": [
        "Serving quantized 70B vision-language models for image generation on dedicated GPU accelerators.",
        "Interactive 70B multimodal model serving requiring dedicated GPU cards and host memory.",
    ],
    "iaas_medium_04": [
        "Checkpointed genomics alignment jobs pausing cleanly on preemption and optimizing for pennies per hour.",
        "Interruptible bioinformatics batch sweeps prioritizing ultra-low hourly spot pricing.",
    ],
    "iaas_medium_05": [
        "Edge CDN origin shield saturating NIC bandwidth while fanning out live telemetry streams.",
        "High-bandwidth CDN shield and stream fan-out node limited by network link speed.",
    ],
    "iaas_medium_06": [
        "Terabyte-scale local scratch disk for DuckDB Parquet compaction and temporary shuffle storage.",
        "High-capacity local NVMe scratch space for DuckDB compaction and shuffle files.",
    ],
    "iaas_medium_07": [
        "Enterprise ERP state server that fails if working set exceeds physical RAM capacity.",
        "Memory-bound ERP backend requiring abundant physical RAM to prevent out-of-memory crashes.",
    ],
    "iaas_medium_08": [
        "Cross-region WireGuard mesh concentrator bottlenecked by packet rate and NIC bandwidth.",
        "VPN mesh gateway constrained strictly by network Gbps and packet throughput.",
    ],
    "iaas_hard_01": [
        "Startup budget: batch LLM inference on spot GPUs balancing GPU count, host RAM, and cheap spot pricing.",
        "Cost-capped LLM batch inference using spot GPUs, needing enough RAM and low spot hourly rates.",
    ],
    "iaas_hard_02": [
        "Real-time ML feature store serving embeddings over 25+ Gbps NICs with hot tensors in RAM and controlled on-demand cost.",
        "Low-latency feature store needing fast network links, large RAM for tensors, and reasonable on-demand pricing.",
    ],
    "iaas_hard_03": [
        "Preemptible petabyte Spark shuffle workers needing big local NVMe, fast network, and low spot prices.",
        "Spot-based Spark shuffle fleet requiring large local NVMe disk, high network Gbps, and cheap spot rates.",
    ],
    "iaas_hard_04": [
        "Synchronous multi-tenant SaaS API tier needing strong vCPU, generous RAM, and predictable on-demand pricing.",
        "Production SaaS API backend requiring high vCPU, ample memory, and non-preemptible on-demand cost.",
    ],
    "iaas_hard_05": [
        "Autonomous driving LiDAR replay streaming from local NVMe into multiple GPUs over fast interconnects.",
        "Sensor replay pipeline combining local NVMe storage, multiple GPUs, and high network bandwidth.",
    ],
    "iaas_hard_06": [
        "Budget-capped genomics assembly needing huge RAM and decent vCPU on cheap spot instances.",
        "Grant-limited de Bruijn graph assembly requiring large memory and solid vCPU at low spot cost.",
    ],
    "iaas_hard_07": [
        "Low-latency HFT feed handler needing fast NICs, high vCPU, local NVMe logging, and zero spot eviction.",
        "Market-data ticker plant prioritizing network Gbps, vCPU speed, local NVMe, and on-demand stability.",
    ],
    "iaas_hard_08": [
        "Balanced staging environment weighting compute, memory, network, and both on-demand and spot pricing evenly.",
        "General-purpose staging cluster balancing vCPU, RAM, network bandwidth, and hourly pricing.",
    ],
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3: Tier 0 SemanticIndex + Tier 1 GeminiDecisionModel on cloud_iaas.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--similarity-threshold", type=float, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--cache-path", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cache_path = args.cache_path or cfg.paths.t1_cache_path
    n_pools = args.n_pools if args.n_pools is not None else (2 if args.dry_run else cfg.cloud_iaas.n_pools)
    pool_size = args.pool_size if args.pool_size is not None else cfg.cloud_iaas.pool_size
    base_seed = cfg.cloud_iaas.seed
    sim_thr = args.similarity_threshold if args.similarity_threshold is not None else cfg.cascade.similarity_threshold

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 3 on synthetic data")

    pools: List[CandidatePool] = [
        sample_cloud_iaas_pool(norm_df, n=pool_size, seed=base_seed + i) for i in range(n_pools)
    ]

    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    s_hash = schema_hash(archetypes, attrs)

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            embedder: Any = DryRunEmbedder()
            model: Any = DryRunSystem1(confidence=0.75)
            model.model_id = "dry_run_t1"
            model.mode = "choice"
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
        else:
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            embedder.warmup()
            model = build_t1_cloud_model(cfg, archetypes)
            t1_cache = Tier1DecisionCache(cache_path)
        t1_unit_cost = cfg.pricing.tier1_per_1k_calls_usd / 1000.0

        score_pool(pools[0], {c: 1.0 / len(attrs) for c in attrs}, "weighted_sum")

        warm_idx_path = tmp_dir / "cloud_iaas_warm_index.db"
        warm_idx = SemanticIndex(warm_idx_path, embedder)

        # 1. Cold Pass (True Cold): fresh empty index per pool
        for pool_idx, pool in enumerate(pools):
            pool_seed = base_seed + pool_idx
            cold_idx = SemanticIndex(tmp_dir / f"cold_{pool_idx}.db", embedder)
            for task in CLOUD_IAAS_TASKS:
                t0 = time.perf_counter()
                hit = cold_idx.query(task.description, similarity_threshold=sim_thr, expected_attributes=attrs)
                t0_ms = (time.perf_counter() - t0) * 1000.0
                if hit is not None:
                    tier_used = "index"
                    weights = hit.weights
                    conf = float("nan")
                    cost_usd = 0.0
                    t_score0 = time.perf_counter()
                    scores = score_pool(pool, weights, "weighted_sum")
                    lat_ms = t0_ms + (time.perf_counter() - t_score0) * 1000.0
                else:
                    tier_used = "decision"
                    pred = t1_cache.predict(model, task.description, attrs, tool_menu, s_hash)
                    weights = pred.weights
                    conf = pred.confidence
                    cost_usd = t1_unit_cost
                    t_score0 = time.perf_counter()
                    scores = score_pool(pool, weights, "weighted_sum")
                    lat_ms = t0_ms + pred.latency_ms + (time.perf_counter() - t_score0) * 1000.0
                    if pool_idx == 0:
                        warm_idx.add(task.description, weights, "weighted_sum")

                reg = regret(pool.df, scores, task.weights, attrs)
                ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
                cos_sim = weight_cosine_similarity(weights, task.weights, attrs)
                mae = float(np.mean(list(weight_mae(weights, task.weights, attrs).values())))
                rows.append(
                    {
                        "pass_kind": "cold",
                        "query_kind": "exact",
                        "difficulty": task.tier,
                        "task_key": task.task_key,
                        "pool_seed": pool_seed,
                        "tier_used": tier_used,
                        "t0_hit": int(tier_used == "index"),
                        "regret": reg,
                        "top1_hit": int(reg <= cfg.eval.top1_hit_regret_tol),
                        "ndcg@5": ndcg5,
                        "w_cos_sim": cos_sim,
                        "w_mae": mae,
                        "confidence": conf,
                        "latency_ms": lat_ms,
                        "t1_cost_usd": cost_usd,
                        "write_back_poison": 0,
                        "is_synthetic_data": False,
                    }
                )

        # 2. Warm Pass (Exact + Paraphrased) against populated warm_idx
        warm_queries = []
        for task in CLOUD_IAAS_TASKS:
            warm_queries.append(("exact", task.description, task))
            for para in CLOUD_IAAS_PARAPHRASES[task.task_key]:
                warm_queries.append(("paraphrased", para, task))

        for pool_idx, pool in enumerate(pools):
            pool_seed = base_seed + pool_idx
            for q_kind, q_text, task in warm_queries:
                t0 = time.perf_counter()
                hit = warm_idx.query(q_text, similarity_threshold=sim_thr, expected_attributes=attrs)
                t0_ms = (time.perf_counter() - t0) * 1000.0
                if hit is not None:
                    tier_used = "index"
                    weights = hit.weights
                    conf = float("nan")
                    cost_usd = 0.0
                    t_score0 = time.perf_counter()
                    scores = score_pool(pool, weights, "weighted_sum")
                    lat_ms = t0_ms + (time.perf_counter() - t_score0) * 1000.0
                else:
                    tier_used = "decision"
                    pred = t1_cache.predict(model, q_text, attrs, tool_menu, s_hash)
                    weights = pred.weights
                    conf = pred.confidence
                    cost_usd = t1_unit_cost
                    t_score0 = time.perf_counter()
                    scores = score_pool(pool, weights, "weighted_sum")
                    lat_ms = t0_ms + pred.latency_ms + (time.perf_counter() - t_score0) * 1000.0
                    warm_idx.add(q_text, weights, "weighted_sum")

                reg = regret(pool.df, scores, task.weights, attrs)
                ndcg5 = ndcg_at_k(pool.df, scores, task.weights, attrs, k=5)
                cos_sim = weight_cosine_similarity(weights, task.weights, attrs)
                mae = float(np.mean(list(weight_mae(weights, task.weights, attrs).values())))
                rows.append(
                    {
                        "pass_kind": "warm",
                        "query_kind": q_kind,
                        "difficulty": task.tier,
                        "task_key": task.task_key,
                        "pool_seed": pool_seed,
                        "tier_used": tier_used,
                        "t0_hit": int(tier_used == "index"),
                        "regret": reg,
                        "top1_hit": int(reg <= cfg.eval.top1_hit_regret_tol),
                        "ndcg@5": ndcg5,
                        "w_cos_sim": cos_sim,
                        "w_mae": mae,
                        "confidence": conf,
                        "latency_ms": lat_ms,
                        "t1_cost_usd": cost_usd,
                        "write_back_poison": int(tier_used == "index" and reg > cfg.eval.write_back_poison_regret_threshold),
                        "is_synthetic_data": False,
                    }
                )

    runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / "stage3_cloud_iaas_indexer_decision.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    pass_rows = []
    for pk in ("cold", "warm"):
        grp = df[df["pass_kind"] == pk]
        t0_hits = grp[grp["tier_used"] == "index"]
        poison_rate = float(t0_hits["write_back_poison"].mean()) if len(t0_hits) > 0 else 0.0
        pass_rows.append(
            [
                pk,
                len(grp),
                f"{grp['t0_hit'].mean() * 100.0:.1f}%",
                f"{grp['t0_hit'].mean() * 100.0:.1f}%",
                f"{grp['latency_ms'].median():.2f}",
                f"{grp['latency_ms'].quantile(0.95):.2f}",
                f"${grp['t1_cost_usd'].sum():.4f}",
                f"{grp['regret'].mean():.4f}",
                f"{grp['top1_hit'].mean():.4f}",
                f"{poison_rate * 100.0:.2f}%",
            ]
        )

    print("\n=== Stage 3: Cold vs Warm (Tier 0 Indexer + Tier 1 Decision) ===")
    print(
        tabulate(
            pass_rows,
            headers=[
                "pass", "n", "t0_hit_rate", "t1_call_reduction", "lat_p50_ms", "lat_p95_ms",
                "t1_cost_usd", "mean_regret", "top1_hit", "write_back_poison_rate",
            ],
            tablefmt="github",
        )
    )

    warm_df = df[df["pass_kind"] == "warm"]
    diff_rows = []
    for diff in ("easy", "medium", "hard"):
        grp = warm_df[warm_df["difficulty"] == diff]
        t0_hits = grp[grp["tier_used"] == "index"]
        poison_rate = float(t0_hits["write_back_poison"].mean()) if len(t0_hits) > 0 else 0.0
        diff_rows.append(
            [
                diff,
                len(grp),
                f"{grp['t0_hit'].mean() * 100.0:.1f}%",
                f"{grp['regret'].mean():.4f}",
                f"{grp['top1_hit'].mean():.4f}",
                f"{grp['w_mae'].mean():.4f}",
                f"{poison_rate * 100.0:.2f}%",
            ]
        )

    print("\n=== Stage 3 Warm Pass by Difficulty ===")
    print(
        tabulate(
            diff_rows,
            headers=["difficulty", "n", "t0_hit_rate", "mean_regret", "top1_hit", "w_mae", "write_back_poison_rate"],
            tablefmt="github",
        )
    )
    print(f"\nSaved: {out_path} (synthetic_rows={int(df['is_synthetic_data'].sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
