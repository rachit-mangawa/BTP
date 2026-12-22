#!/usr/bin/env python3
"""Stage 4 WS-DREAM #2 real temporal drift evaluation through CascadeController."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tabulate import tabulate

from _dry_run import DryRunEmbedder, DryRunSystem1
from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import normalize_benefit_oriented
from cascade_qos.data.tasks import (
    WSDREAM_ATTRIBUTE_COLUMNS,
    WSDREAM_GLOBAL_FIXED_WEIGHTS,
    WSDREAM_TASK_LOOKUP_TABLE,
    WSDREAM_TASK_PROFILES,
    get_wsdream_lookup_weights,
)
from cascade_qos.data.wsdream import load_wsdream_dataset2_long
from cascade_qos.eval.drift import wsdream2_to_drift_sequence
from cascade_qos.eval.metrics import cumulative_drift_regret
from cascade_qos.mcdm.topsis import topsis
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.rate_limit import RateLimiter
from cascade_qos.tiers.tier0_index import SemanticIndex, SentenceTransformerEmbedder
from cascade_qos.tiers.tier1_cache import Tier1DecisionCache, schema_hash
from cascade_qos.tiers.tier1_gemini_decision import GeminiDecisionModel
from cascade_qos.tiers.backends import MockBackend, build_backend_from_config
from cascade_qos.tiers.reasoners import AgentController, DirectWeightReasoner
from cascade_qos.tiers.tier2_cache import Tier2LLMCache
from cascade_qos.types import CandidatePool


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 WS-DREAM #2 Real Temporal Drift Evaluation.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--n-rounds", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=9000)
    parser.add_argument("--runs-dir", type=str, default=None)
    parser.add_argument("--locked-params", default="results/runs/stage4_locked_params.json")
    parser.add_argument("--t1-cache", default="results/cache/tier1_decision_cache.jsonl")
    parser.add_argument("--t2-cache", default="results/cache/tier2_llm_cache.jsonl")
    args = parser.parse_args()

    cfg = load_config(args.config)
    locked_p = Path(args.locked_params)
    locked = json.loads(locked_p.read_text(encoding="utf-8")) if locked_p.exists() else {}
    tau_t0 = float(locked.get("tau_t0_star", cfg.cascade.similarity_threshold))
    tau_t1 = float(locked.get("tau_t1_star", cfg.cascade.confidence_threshold))
    tau_write = float(locked.get("tau_write_star", cfg.cascade.write_back_confidence_threshold))
    allow_t2_wb = False  # ADR-003: never write Tier 2 decisions back to Tier 0 in Stage 4

    n_trials = args.n_trials if args.n_trials is not None else (2 if args.dry_run else 10)
    n_rounds = 6 if args.dry_run else args.n_rounds
    pool_size = args.pool_size
    degrade_start = max(1, n_rounds // 3)

    ws2_dir = Path(cfg.paths.data_dir) / "raw" / "wsdream2"
    rt_path = ws2_dir / "rtdata.txt"
    tp_path = ws2_dir / "tpdata.txt"
    if not (rt_path.exists() and tp_path.exists()):
        raise FileNotFoundError(f"WS-DREAM #2 raw files not found at {ws2_dir}")

    rt_df = load_wsdream_dataset2_long(rt_path, "response_time")
    tp_df = load_wsdream_dataset2_long(tp_path, "throughput")
    rt_users = wsdream2_to_drift_sequence(rt_df, list(range(min(100, pool_size * 3))), value_col="response_time")
    tp_users = wsdream2_to_drift_sequence(tp_df, list(range(min(100, pool_size * 3))), value_col="throughput")
    common_users = sorted(set(rt_users.keys()) & set(tp_users.keys()))
    if not common_users:
        raise RuntimeError("No common users found in WS-DREAM #2 raw data")

    ws_attrs = WSDREAM_ATTRIBUTE_COLUMNS
    tool_menu = tuple(cfg.agent.tool_menu)
    archetypes = cfg.cascade.qos_archetypes or {}
    s_hash = schema_hash(archetypes, ws_attrs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            embedder: Any = DryRunEmbedder()
            t1_model: Any = DryRunSystem1(confidence=0.40)
            t1_model.model_id = "dry_run_t1"
            t1_model.mode = "choice"
            w_dry = {"response_time": 0.25, "throughput": 0.75}
            t2_backend: Any = MockBackend(
                fixed_response=json.dumps({"weights": w_dry, "strategy": "topsis", "justification": "dry_run"})
            )
            t1_cache = Tier1DecisionCache(tmp_dir / "t1_cache.jsonl")
            t2_cache = Tier2LLMCache(tmp_dir / "t2_cache.jsonl")
        else:
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            embedder.warmup()
            t1_model = GeminiDecisionModel(
                model_id=cfg.cascade.gemini_decision_model,
                api_version=cfg.cascade.gemini_decision_api_version,
                api_key_env=cfg.cascade.gemini_decision_api_key_env,
                mode="choice",
                confidence_agg=cfg.cascade.confidence_agg,
                qos_archetypes=archetypes,
                rate_limiter=RateLimiter(cfg.rate_limit.tier1_min_interval_s),
                max_retries=cfg.rate_limit.max_retries,
                backoff_base_s=cfg.rate_limit.backoff_base_s,
                backoff_max_s=cfg.rate_limit.backoff_max_s,
            )
            t1_cache = Tier1DecisionCache(args.t1_cache)
            t2_backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            t2_cache = Tier2LLMCache(args.t2_cache)

        t2_ctrl = AgentController(
            backend=t2_backend,
            attribute_cols=ws_attrs,
            memory_path=tmp_dir / "memory.jsonl" if args.dry_run else cfg.paths.wsdream_memory_path,
            tool_menu=tool_menu,
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=DirectWeightReasoner(),
        )
        cascade_ctrl = CascadeController(
            agent_controller=t2_ctrl,
            semantic_index=SemanticIndex(tmp_dir / "wsdream2_idx.db", embedder),
            system1_model=t1_model,
            similarity_threshold=tau_t0,
            confidence_threshold=tau_t1,
            write_back_tier1=True,
            write_back_confidence_threshold=tau_write,
            allow_tier2_write_back=allow_t2_wb,
        )

        rows: List[Dict[str, Any]] = []
        conditions = ("global_fixed", "lookup_table", "naive_service_id_cache", "cascade")
        for prof in WSDREAM_TASK_PROFILES:
            ref_w = WSDREAM_TASK_LOOKUP_TABLE[prof.key]
            w_vec = np.array([ref_w[c] for c in ws_attrs], dtype=float)
            lu_w = get_wsdream_lookup_weights(prof.key)
            for trial_i in range(n_trials):
                trial_seed = args.base_seed + trial_i
                uid = common_users[trial_i % len(common_users)]
                rt_mat = rt_users[uid].iloc[:n_rounds, :pool_size]
                tp_mat = tp_users[uid].iloc[:n_rounds, :pool_size]
                pools: List[pd.DataFrame] = []
                for r_idx in range(min(n_rounds, len(rt_mat), len(tp_mat))):
                    raw_p = pd.DataFrame(
                        {
                            "response_time": rt_mat.iloc[r_idx].to_numpy(dtype=float),
                            "throughput": tp_mat.iloc[r_idx].to_numpy(dtype=float),
                        },
                        index=[f"ws_{sid}" for sid in rt_mat.columns],
                    )
                    raw_p = raw_p.fillna(raw_p.median()).fillna(0.5)
                    pools.append(normalize_benefit_oriented(raw_p, ws_attrs, cost_attributes=["response_time"]))

                if len(pools) < 2:
                    continue
                target = topsis(CandidatePool(pools[0], ws_attrs), ref_w).sort_values(ascending=False).index[0]
                round_ref_scores = [
                    pd.Series(p_df.loc[:, list(ws_attrs)].to_numpy(dtype=float) @ w_vec, index=p_df.index)
                    for p_df in pools
                ]

                for cond in conditions:
                    tiers_list: List[str] = []
                    cached_id: List[object] = []
                    trace: List[object] = []
                    t1_conf: Any = None
                    for p_df in pools:
                        cp = CandidatePool(p_df, ws_attrs)
                        if cond == "global_fixed":
                            tiers_list.append("baseline")
                            trace.append(topsis(cp, WSDREAM_GLOBAL_FIXED_WEIGHTS).sort_values(ascending=False).index[0])
                        elif cond == "lookup_table":
                            tiers_list.append("baseline")
                            trace.append(topsis(cp, lu_w).sort_values(ascending=False).index[0])
                        elif cond == "naive_service_id_cache":
                            tiers_list.append("naive_cache")
                            if not cached_id:
                                cached_id.append(topsis(cp, lu_w).sort_values(ascending=False).index[0])
                            trace.append(cached_id[0])
                        elif cond == "cascade":
                            dec = cascade_ctrl.decide_with_caches(
                                prof.description,
                                cp,
                                t1_cache=t1_cache,
                                t2_cache=t2_cache,
                                strategy_override="topsis",
                                schema_hash_str=s_hash,
                                llm_provider=cfg.llm.provider,
                                llm_model=cfg.llm.model,
                                reasoner_mode="DirectWeightReasoner",
                                llm_temperature=cfg.llm.temperature,
                                tier1_label="decision",
                                allow_write_back=True,
                            )
                            tiers_list.append(dec.tier)
                            if t1_conf is None:
                                t1_conf = dec.tier1_confidence
                            trace.append(dec.top_service_id())

                    round_regrets = [float(rs.max() - rs.loc[trace[ri]]) for ri, rs in enumerate(round_ref_scores)]
                    cum_reg = cumulative_drift_regret(round_regrets, start_round=degrade_start)
                    lag = next((i - degrade_start for i in range(degrade_start, len(trace)) if trace[i] != target), None)
                    rows.append(
                        {
                            "task_key": prof.key,
                            "trial_seed": trial_seed,
                            "condition": cond,
                            "target_service_id": target,
                            "degrade_start_round": degrade_start,
                            "n_rounds": len(pools),
                            "profile": "wsdream2",
                            "lag_rounds": lag if lag is not None else "",
                            "censored": lag is None,
                            "trace_json": str(trace),
                            "round_regrets_json": json.dumps(round_regrets),
                            "cumulative_drift_regret": cum_reg,
                            "tier": tiers_list[0] if tiers_list else "",
                            "tier1_confidence": t1_conf if t1_conf is not None else "",
                            "tiers_json": json.dumps(tiers_list),
                            "is_synthetic_data": False,
                            "n_switches": sum(1 for i in range(1, len(trace)) if trace[i] != trace[i - 1]),
                        }
                    )

        runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        out_path = runs_dir / "stage4_wsdream2_real_drift.csv"
        df = pd.DataFrame(rows)
        df.to_csv(out_path, index=False)

        summary = []
        for cond in conditions:
            sub = df[df["condition"] == cond]
            if sub.empty:
                continue
            summary.append([
                cond,
                len(sub),
                f"{sub['cumulative_drift_regret'].mean():.4f}",
                f"{sub['n_switches'].mean():.1f}",
            ])
        print(f"\n=== Stage 4 WS-DREAM #2 Real Drift (trials={n_trials}, rounds={n_rounds}) ===")
        print(tabulate(summary, headers=["condition", "n", "cum_drift_regret", "n_switches"], tablefmt="github"))
        print(f"Saved: {out_path} (synthetic_rows={int(df['is_synthetic_data'].sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
