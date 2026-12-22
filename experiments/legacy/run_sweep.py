#!/usr/bin/env python3
"""Cost-Quality threshold sweep (Laya confidence gate vs. Random Router)."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _dry_run import DryRunSweepSystem1

from cascade_qos.config import load_config
from cascade_qos.data.preprocessing import sample_candidate_pool
from cascade_qos.data.qws import load_qws_normalized
from cascade_qos.data.tasks import HELD_OUT_TASKS, TASK_LOOKUP_TABLE, TASK_PROFILES
from cascade_qos.eval.metrics import (
    cost_quality_curve,
    random_router_baseline,
    regret,
    silent_mistake_rate,
)
from cascade_qos.mcdm.dispatch import score_pool
from cascade_qos.tiers.tier1_gemini_decision import build_system1_from_config
from cascade_qos.tiers.backends import MockBackend, build_backend_from_config
from cascade_qos.tiers.reasoners import AgentController, ClassificationReasoner
from cascade_qos.tiers.validation import validate_agent_output
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS, CandidatePool


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tier1", choices=["gemini_decision", "laya"], default=None)
    parser.add_argument("--n-pools", type=int, default=None)
    parser.add_argument("--pool-size", type=int, default=None)
    parser.add_argument("--confidence-agg", choices=["min", "mean"], default=None)
    parser.add_argument("--output-csv", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    scfg = cfg.sweep
    n_pools = args.n_pools if args.n_pools is not None else scfg.n_pools
    pool_size = args.pool_size if args.pool_size is not None else scfg.pool_size
    norm_df, _ = load_qws_normalized(cfg.paths.data_dir)
    tasks = (
        [(p.key, p.description, TASK_LOOKUP_TABLE[p.key]) for p in TASK_PROFILES[: scfg.n_profiles]]
        + [(f"held_out_{i}", t.description, TASK_LOOKUP_TABLE[t.nearest_profile_key]) for i, t in enumerate(HELD_OUT_TASKS[: scfg.n_held_out])]
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        if args.dry_run:
            w = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}
            backend = MockBackend(fixed_response=json.dumps({"weights": w, "strategy": "topsis", "justification": "dry_run"}))
            sys1 = DryRunSweepSystem1()
        else:
            backend = build_backend_from_config(cfg.llm, rate_limit=cfg.rate_limit)
            sys1 = build_system1_from_config(
                cfg,
                confidence_agg=args.confidence_agg or cfg.cascade.confidence_agg,
                tier1_backend=args.tier1,
            )
            sys1.warmup()

        agent_ctrl = AgentController(
            backend=backend,
            attribute_cols=QWS_ATTRIBUTE_COLUMNS,
            memory_path=tmp_dir / "memory.jsonl",
            tool_menu=tuple(cfg.agent.tool_menu),
            reasoning_strategy=ClassificationReasoner(),
        )

        confidences, laya_regrets, llm_regrets = [], [], []
        for _, desc, ref_w in tasks:
            prop = sys1.predict_intent(desc, QWS_ATTRIBUTE_COLUMNS, agent_ctrl.tool_menu)
            val = validate_agent_output(
                {"weights": prop.weights, "strategy": prop.strategy, "justification": "tier1"},
                desc,
                QWS_ATTRIBUTE_COLUMNS,
                agent_ctrl.tool_menu,
            )
            for pool_i in range(n_pools):
                pool = CandidatePool(
                    sample_candidate_pool(norm_df, n=pool_size, seed=scfg.seed + pool_i),
                    QWS_ATTRIBUTE_COLUMNS,
                )
                laya_r = regret(pool.df, score_pool(pool, val.weights, val.strategy), ref_w, QWS_ATTRIBUTE_COLUMNS)
                llm_r = regret(pool.df, agent_ctrl.decide(desc, pool, use_cache=False).ranking, ref_w, QWS_ATTRIBUTE_COLUMNS)
                confidences.append(prop.confidence)
                laya_regrets.append(laya_r)
                llm_regrets.append(llm_r)

    thresholds = list(scfg.thresholds)
    curve = cost_quality_curve(confidences, laya_regrets, llm_regrets, thresholds)
    rand_rows = random_router_baseline(
        laya_regrets,
        llm_regrets,
        [r[1] for r in curve],
        n_trials=scfg.random_router_trials,
        seed=scfg.random_router_seed,
    )

    out_rows = []
    for (thr, esc, cas_reg), (_, rand_reg, rand_std) in zip(curve, rand_rows):
        tiers = ["laya" if c >= thr else "llm" for c in confidences]
        regs = [lr if c >= thr else mr for c, lr, mr in zip(confidences, laya_regrets, llm_regrets)]
        out_rows.append({
            "threshold": thr,
            "escalation_rate": round(esc, 4),
            "cascade_mean_regret": round(cas_reg, 6),
            "random_router_mean_regret": round(rand_reg, 6),
            "random_router_std": round(rand_std, 6),
            "silent_mistake_rate": round(
                silent_mistake_rate(tiers, regs, regret_threshold=cfg.eval.silent_mistake_regret_threshold),
                4,
            ),
        })

    out_df = pd.DataFrame(out_rows)
    out_path = Path(args.output_csv) if args.output_csv else Path(cfg.paths.tables_dir) / "cost_quality_curve.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    print(out_df.to_markdown(index=False))
    print(f"\nSaved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
