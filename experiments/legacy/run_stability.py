#!/usr/bin/env python3
"""Repeated-prompt stability check (§4.1) at configurable temperature."""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.qws import load_qws_normalized
from cascade_qos.data.tasks import TASK_PROFILES
from cascade_qos.eval.stress import run_stability_protocol
from cascade_qos.tiers.backends import MockBackend, build_backend_from_config
from cascade_qos.tiers.reasoners import AgentController, ClassificationReasoner
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tier1", choices=["gemini_decision", "laya"], default=None)
    parser.add_argument("--n-repeats", type=int, default=None)
    parser.add_argument("--n-tasks", type=int, default=None)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--pool-seed", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--output-csv", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    stcfg = cfg.stability
    n_repeats = args.n_repeats if args.n_repeats is not None else stcfg.stability_repeats
    n_tasks = args.n_tasks if args.n_tasks is not None else stcfg.n_tasks
    pool_size = args.pool_size if args.pool_size is not None else stcfg.pool_size
    pool_seed = args.pool_seed if args.pool_seed is not None else stcfg.seed
    temperature = args.temperature if args.temperature is not None else (stcfg.stability_temperatures[0] if stcfg.stability_temperatures else cfg.llm.temperature)

    norm_df, _ = load_qws_normalized(cfg.paths.data_dir)
    pool = CandidatePool(sample_candidate_pool(norm_df, n=pool_size, seed=pool_seed), QWS_ATTRIBUTE_COLUMNS)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            n_attrs = len(QWS_ATTRIBUTE_COLUMNS)
            other = 0.7 / (n_attrs - 1)
            w1 = {c: (0.3 if i == 0 else other) for i, c in enumerate(QWS_ATTRIBUTE_COLUMNS)}
            w2 = {c: (0.3 if i == 1 else other) for i, c in enumerate(QWS_ATTRIBUTE_COLUMNS)}
            r1 = json.dumps({"weights": w1, "strategy": "topsis", "justification": "dry1"})
            r2 = json.dumps({"weights": w2, "strategy": "topsis", "justification": "dry2"})
            backend = MockBackend(responses=[r1, r2] * (n_repeats * n_tasks))
        else:
            backend = build_backend_from_config(replace(cfg.llm, temperature=temperature), rate_limit=cfg.rate_limit)

        ctrl = AgentController(
            backend=backend,
            attribute_cols=QWS_ATTRIBUTE_COLUMNS,
            memory_path=tmp_dir / "memory.jsonl",
            tool_menu=tuple(cfg.agent.tool_menu),
            reasoning_strategy=ClassificationReasoner(),
        )
        rows = []
        for profile in TASK_PROFILES[:n_tasks]:
            res = run_stability_protocol(ctrl, profile.description, pool, n_repeats=n_repeats)
            rows.append({
                "task_key": profile.key,
                "agreement_rate": round(1.0 - res.service_stability, 4),
                "service_disagreement": round(res.service_stability, 4),
                "weight_variance": round(res.weight_variance, 6),
            })

    df = pd.DataFrame(rows)
    out_path = Path(args.output_csv) if args.output_csv else Path(cfg.paths.tables_dir) / "stability_check.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(df.to_markdown(index=False))
    print(f"\nMean agreement (temp={temperature}): {np.mean(df['agreement_rate']):.4f} | Saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
