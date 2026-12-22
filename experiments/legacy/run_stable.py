#!/usr/bin/env python3
"""Cold vs. Warm QWS benchmark across baselines, agent, and 3-tier cascade."""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _dry_run import DryRunEmbedder, DryRunSystem1

from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.qws import load_qws_normalized
from cascade_qos.data.tasks import HELD_OUT_TASKS, TASK_PROFILES
from cascade_qos.eval.metrics import (
    escalation_rate,
    latency_percentiles_by_pass,
    silent_mistake_rate,
    tier_traffic_split,
    top1_hit_rate,
)
from cascade_qos.eval.stable import STABLE_KEY_COLUMNS, STABLE_RESULT_FIELDS, run_stable_protocol
from cascade_qos.eval.storage import CsvStorage
from cascade_qos.tiers.backends import MockBackend, build_backend_from_config
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.reasoners import AgentController, ClassificationReasoner
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier1_gemini_decision import build_system1_from_config
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tier1", choices=["gemini_decision", "laya"], default=None)
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--n-passes", type=int, default=None)
    parser.add_argument("--conditions", type=str, default="global_fixed,lookup_table,cascade")
    parser.add_argument("--similarity-threshold", type=float, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--confidence-agg", choices=["min", "mean"], default=None)
    parser.add_argument("--fresh-index", action="store_true")
    parser.add_argument("--output-csv", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    norm_df, is_synth = load_qws_normalized(cfg.paths.data_dir)
    n_pools = args.n_pools or (3 if args.dry_run else cfg.eval.n_pools)
    pool_size = args.pool_size or cfg.eval.pool_size
    n_passes = args.n_passes or cfg.eval.n_passes
    sim_thr = args.similarity_threshold if args.similarity_threshold is not None else cfg.cascade.similarity_threshold
    conf_thr = args.confidence_threshold if args.confidence_threshold is not None else cfg.cascade.confidence_threshold
    conf_agg = args.confidence_agg or cfg.cascade.confidence_agg
    conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())

    model_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", cfg.llm.model)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
            backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "dry_run"}))
            embedder, sys1 = DryRunEmbedder(), DryRunSystem1()
            idx_path = tmp_dir / f"stable_index_{model_tag}.db"
            mem_path = tmp_dir / "memory.jsonl"
            out_csv = Path(args.output_csv) if args.output_csv else tmp_dir / f"stable_{model_tag}.csv"
        else:
            from cascade_qos.tiers.tier0_index import SentenceTransformerEmbedder

            backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            sys1 = build_system1_from_config(cfg, confidence_agg=conf_agg, tier1_backend=args.tier1)
            mem_path = Path(cfg.paths.memory_path)
            idx_path = mem_path.parent / f"stable_index_{model_tag}.db"
            out_csv = Path(args.output_csv) if args.output_csv else Path(cfg.paths.runs_dir) / f"stable_{model_tag}.csv"

        if args.fresh_index and idx_path.exists():
            idx_path.unlink()

        agent_ctrl = AgentController(
            backend=backend,
            attribute_cols=QWS_ATTRIBUTE_COLUMNS,
            memory_path=mem_path,
            tool_menu=tuple(cfg.agent.tool_menu),
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=ClassificationReasoner(),
        )
        cascade_ctrl = None
        if "cascade" in conditions:
            cascade_ctrl = CascadeController(
                agent_controller=agent_ctrl,
                semantic_index=SemanticIndex(idx_path, embedder),
                system1_model=sys1,
                similarity_threshold=sim_thr,
                confidence_threshold=conf_thr,
                write_back_tier1=cfg.cascade.write_back_tier1,
            )
            cascade_ctrl.warmup(CandidatePool(sample_candidate_pool(norm_df, n=pool_size, seed=999), QWS_ATTRIBUTE_COLUMNS))

        storage = CsvStorage(out_csv, STABLE_KEY_COLUMNS, STABLE_RESULT_FIELDS)
        df = run_stable_protocol(
            norm_df,
            QWS_ATTRIBUTE_COLUMNS,
            storage,
            agent_ctrl,
            n_pools=n_pools,
            pool_size=pool_size,
            base_seed=cfg.protocol.stable.base_seed,
            is_synthetic_data=is_synth,
            task_profiles=TASK_PROFILES[:4] if args.dry_run else TASK_PROFILES,
            held_out_tasks=HELD_OUT_TASKS[:2] if args.dry_run else HELD_OUT_TASKS,
            conditions=conditions,
            n_passes=n_passes,
            cascade_controller=cascade_ctrl,
            include_paraphrased_warm=cfg.eval.include_paraphrased_warm,
            paraphrases_per_task=1 if args.dry_run else cfg.eval.paraphrases_per_task,
            silent_mistake_regret_threshold=cfg.eval.silent_mistake_regret_threshold,
        )

    cas = df[df["condition"] == "cascade"]
    if len(cas) > 0:
        cold = cas[cas["pass_kind"] == "cold"]
        warm = cas[cas["pass_kind"] == "warm"]
        print(f"Tier Split Cold: {tier_traffic_split(cold['tier'].tolist())} | Warm: {tier_traffic_split(warm['tier'].tolist())}")
        print(f"Top-1 Hit Rate: {top1_hit_rate(cas['regret'].tolist()):.4f} | SMR: {silent_mistake_rate(cas['tier'].tolist(), cas['regret'].tolist(), regret_threshold=cfg.eval.silent_mistake_regret_threshold):.4f}")
        print(f"Latency P50/P95: {latency_percentiles_by_pass(cas['latency_seconds'].tolist(), cas['pass_kind'].tolist())} | Escalation: {escalation_rate(cas['tier'].tolist(), cas['pass_kind'].tolist())}")
    print(f"Saved {len(df)} rows to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
