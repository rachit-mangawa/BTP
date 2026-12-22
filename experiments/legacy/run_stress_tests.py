#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _dry_run import DryRunEmbedder, DryRunSystem1

from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.qws import load_qws_normalized
from cascade_qos.data.tasks import TASK_PROFILES
from cascade_qos.eval.stress import (
    run_missingness_protocol,
    run_online_stream_protocol,
    run_scalability_protocol,
    run_stability_protocol,
    run_threshold_grid_protocol,
)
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
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    norm_df, _ = load_qws_normalized(cfg.paths.data_dir)
    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg.paths.runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
            backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "dry"}))
            embedder, sys1 = DryRunEmbedder(), DryRunSystem1()
        else:
            from cascade_qos.tiers.tier0_index import SentenceTransformerEmbedder

            backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            embedder = SentenceTransformerEmbedder(cfg.cascade.embedder_model)
            sys1 = build_system1_from_config(cfg, tier1_backend=args.tier1)

        agent_ctrl = AgentController(
            backend=backend,
            attribute_cols=QWS_ATTRIBUTE_COLUMNS,
            memory_path=tmp_dir / "mem.jsonl",
            tool_menu=tuple(cfg.agent.tool_menu),
            k_memory=cfg.agent.k_memory,
            reasoning_strategy=ClassificationReasoner(),
        )
        cas_ctrl = CascadeController(
            agent_controller=agent_ctrl,
            semantic_index=SemanticIndex(tmp_dir / "idx.db", embedder),
            system1_model=sys1,
            similarity_threshold=cfg.cascade.similarity_threshold,
            confidence_threshold=cfg.cascade.confidence_threshold,
            write_back_tier1=cfg.cascade.write_back_tier1,
        )

        pool_sizes = [25, 100, 250] if args.dry_run else cfg.scalability.pool_sizes
        n_rep = 1 if args.dry_run else cfg.scalability.n_repeats
        sc_df = run_scalability_protocol(
            norm_df, QWS_ATTRIBUTE_COLUMNS, cas_ctrl, agent_ctrl,
            pool_sizes=pool_sizes, n_repeats=n_rep, seed=cfg.scalability.seed,
        )
        sc_df.to_csv(out_dir / "scalability.csv", index=False)

        miss_df = run_missingness_protocol(
            norm_df, QWS_ATTRIBUTE_COLUMNS, cas_ctrl, agent_ctrl,
            fractions=cfg.missingness.fractions,
            imputation_strategy=cfg.missingness.imputation_strategy,
            n_pools=2 if args.dry_run else cfg.missingness.n_pools,
            pool_size=cfg.missingness.pool_size,
            seed=cfg.missingness.seed,
        )
        miss_df.to_csv(out_dir / "missingness.csv", index=False)

        onl_df = run_online_stream_protocol(
            norm_df, QWS_ATTRIBUTE_COLUMNS, cas_ctrl,
            n_requests=20 if args.dry_run else cfg.online_stream.n_requests,
            rolling_window=cfg.online_stream.rolling_window,
            pool_size=cfg.eval.pool_size,
            seed=cfg.online_stream.seed,
            input_per_1m_usd=cfg.pricing.default_input_per_1m_usd,
            output_per_1m_usd=cfg.pricing.default_output_per_1m_usd,
            tier1_per_1k_calls_usd=cfg.pricing.tier1_per_1k_calls_usd,
        )
        onl_df.to_csv(out_dir / "online_stream.csv", index=False)

        grid_idx = [0]
        def _idx_factory():
            grid_idx[0] += 1
            return SemanticIndex(tmp_dir / f"grid_{grid_idx[0]}.db", embedder)

        tg_df = run_threshold_grid_protocol(
            norm_df, QWS_ATTRIBUTE_COLUMNS, agent_ctrl, _idx_factory, sys1,
            similarity_thresholds=[0.80, 0.85] if args.dry_run else cfg.threshold_grid.similarity_thresholds,
            confidence_thresholds=[0.60, 0.70] if args.dry_run else cfg.threshold_grid.confidence_thresholds,
            n_pools=1 if args.dry_run else cfg.threshold_grid.n_pools,
            pool_size=cfg.threshold_grid.pool_size,
            seed=cfg.threshold_grid.seed,
        )
        tg_df.to_csv(out_dir / "threshold_grid.csv", index=False)

        stab_rows = []
        stab_pool = CandidatePool(sample_candidate_pool(norm_df, n=cfg.stability.pool_size, seed=cfg.stability.seed), QWS_ATTRIBUTE_COLUMNS)
        for temp in cfg.stability.stability_temperatures:
            if not args.dry_run:
                b_t = build_backend_from_config(replace(cfg.llm, temperature=temp), rate_limit=cfg.rate_limit)
                c_t = AgentController(b_t, QWS_ATTRIBUTE_COLUMNS, tmp_dir / f"stab_{temp}.jsonl", tuple(cfg.agent.tool_menu), reasoning_strategy=ClassificationReasoner())
            else:
                c_t = agent_ctrl
            for prof in TASK_PROFILES[: (2 if args.dry_run else cfg.stability.n_tasks)]:
                res = run_stability_protocol(c_t, prof.description, stab_pool, n_repeats=2 if args.dry_run else cfg.stability.stability_repeats)
                stab_rows.append({
                    "temperature": temp,
                    "task_key": prof.key,
                    "agreement_rate": 1.0 - res.service_stability,
                    "service_disagreement": res.service_stability,
                    "weight_variance": res.weight_variance,
                })
        pd.DataFrame(stab_rows).to_csv(out_dir / "stability_multi_temp.csv", index=False)

    print(f"Saved stress test CSVs to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
