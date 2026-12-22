#!/usr/bin/env python3
"""3-profile drift benchmark under equal re-evaluation cadence (K=1)."""
from __future__ import annotations

import argparse
import json
import re
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _dry_run import DryRunEmbedder, DryRunSystem1

from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.qws import load_qws_normalized
from cascade_qos.data.tasks import HELD_OUT_TASKS, TASK_PROFILES, WSDREAM_ATTRIBUTE_COLUMNS
from cascade_qos.eval.drift_eval import (
    DRIFT_KEY_COLUMNS,
    DRIFT_RESULT_FIELDS,
    run_drift_protocol,
    run_wsdream2_drift_protocol,
)
from cascade_qos.eval.storage import CsvStorage
from cascade_qos.tiers.cascade import CascadeController
from cascade_qos.tiers.tier0_index import SemanticIndex
from cascade_qos.tiers.tier1_gemini_decision import build_system1_from_config
from cascade_qos.tiers.backends import MockBackend, build_backend_from_config
from cascade_qos.tiers.reasoners import (
    AgentController,
    ClassificationReasoner,
    DirectWeightReasoner,
)
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tier1", choices=["gemini_decision", "laya"], default=None)
    parser.add_argument("--n-trials", type=int, default=None)
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--profile", choices=["sudden", "gradual", "sudden_then_recover", "wsdream2", "all"], default="all")
    parser.add_argument("--include-held-out", action="store_true")
    parser.add_argument("--conditions", type=str, default="global_fixed,lookup_table,naive_service_id_cache,cascade")
    parser.add_argument("--similarity-threshold", type=float, default=None)
    parser.add_argument("--confidence-threshold", type=float, default=None)
    parser.add_argument("--confidence-agg", choices=["min", "mean"], default=None)
    parser.add_argument("--fresh-index", action="store_true")
    parser.add_argument("--output-csv", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg.protocol.drift
    norm_df, is_synth = load_qws_normalized(cfg.paths.data_dir)
    n_trials = args.n_trials or (1 if args.dry_run else dcfg.n_trials)
    profiles = list(dcfg.degradation_profiles) if args.profile == "all" else [args.profile]
    conditions = tuple(c.strip() for c in args.conditions.split(",") if c.strip())
    selected_profiles = (
        list(TASK_PROFILES[: args.n_tasks])
        if args.n_tasks is not None
        else (list(TASK_PROFILES[:2]) if args.dry_run else list(TASK_PROFILES))
    )
    selected_held_out = list(HELD_OUT_TASKS[:1] if args.dry_run else HELD_OUT_TASKS) if args.include_held_out else []

    sim_thr = args.similarity_threshold if args.similarity_threshold is not None else cfg.cascade.similarity_threshold
    conf_thr = args.confidence_threshold if args.confidence_threshold is not None else cfg.cascade.confidence_threshold
    conf_agg = args.confidence_agg or cfg.cascade.confidence_agg
    model_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", cfg.llm.model)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
            backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "dry_run"}))
            embedder, sys1 = DryRunEmbedder(), DryRunSystem1()
            idx_path = tmp_dir / f"drift_index_{model_tag}.db"
            mem_path = tmp_dir / "memory.jsonl"
            out_csv = Path(args.output_csv) if args.output_csv else tmp_dir / f"drift_{model_tag}.csv"
        else:
            from cascade_qos.tiers.tier0_index import SentenceTransformerEmbedder

            backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            sys1 = build_system1_from_config(cfg, confidence_agg=conf_agg, tier1_backend=args.tier1)
            mem_path = Path(cfg.paths.wsdream_memory_path if args.profile == "wsdream2" else cfg.paths.memory_path)
            idx_prefix = "wsdream2_drift_index" if args.profile == "wsdream2" else "drift_index"
            idx_path = mem_path.parent / f"{idx_prefix}_{model_tag}.db"
            out_csv = Path(args.output_csv) if args.output_csv else Path(cfg.paths.runs_dir) / f"drift_{model_tag}.csv"

        if args.fresh_index and idx_path.exists():
            idx_path.unlink()

        drift_attrs = WSDREAM_ATTRIBUTE_COLUMNS if args.profile == "wsdream2" else QWS_ATTRIBUTE_COLUMNS
        reasoner = DirectWeightReasoner() if args.profile == "wsdream2" else ClassificationReasoner()
        agent_ctrl = AgentController(
            backend=backend,
            attribute_cols=drift_attrs,
            memory_path=mem_path,
            tool_menu=tuple(cfg.agent.tool_menu),
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=reasoner,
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
            warmup_pool = (
                None
                if args.profile == "wsdream2"
                else CandidatePool(sample_candidate_pool(norm_df, n=dcfg.pool_size, seed=dcfg.base_seed), QWS_ATTRIBUTE_COLUMNS)
            )
            cascade_ctrl.warmup(warmup_pool)

        storage = CsvStorage(out_csv, DRIFT_KEY_COLUMNS, DRIFT_RESULT_FIELDS)
        results = None
        for prof in profiles:
            if prof == "wsdream2":
                continue
            results = run_drift_protocol(
                norm_df,
                QWS_ATTRIBUTE_COLUMNS,
                storage,
                agent_ctrl,
                n_trials=n_trials,
                pool_size=dcfg.pool_size,
                n_rounds=dcfg.n_rounds,
                degrade_start_round=dcfg.degrade_start_round,
                degradation_profile=prof,
                degradation_magnitude=dcfg.degradation_magnitude,
                static_reevaluation_period=dcfg.static_reevaluation_period,
                base_seed=dcfg.base_seed,
                is_synthetic_data=is_synth,
                task_profiles=selected_profiles,
                held_out_tasks=selected_held_out,
                conditions=conditions,
                cascade_controller=cascade_ctrl,
            )
        if args.profile in ("wsdream2", "all"):
            results = run_wsdream2_drift_protocol(
                cfg.paths.data_dir,
                storage,
                agent_ctrl,
                cascade_controller=cascade_ctrl,
                n_trials=n_trials,
                pool_size=dcfg.pool_size,
                n_rounds=dcfg.n_rounds,
                base_seed=cfg.wsdream.seed,
                conditions=conditions,
                allow_synthetic_fallback=(args.profile != "wsdream2"),
            )
    print(f"Saved {len(results)} drift rows to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
