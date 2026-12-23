#!/usr/bin/env python3
"""Stage 4 Tier 2 LLM repeated-prompt stability check on Cloud IaaS."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tabulate import tabulate

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scripts.config import load_config
from scripts.data.cloud_iaas import load_cloud_iaas_normalized, sample_cloud_iaas_pool
from scripts.data.tasks import CLOUD_IAAS_TASK_PROFILE_BY_KEY, CLOUD_IAAS_TASKS
from scripts.eval.metrics import stability
from scripts.eval.stress import run_stability_protocol
from scripts.tiers.backends import MockBackend, build_backend_from_config
from scripts.tiers.reasoners import AgentController, DirectWeightReasoner
from scripts.tiers.tier1_local_embed import DEFAULT_CLOUD_IAAS_ARCHETYPES
from scripts.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS


def _mean_pairwise_l1(weights_list: List[Dict[str, float]], attrs: List[str]) -> float:
    n = len(weights_list)
    if n < 2:
        return 0.0
    dists: List[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(sum(abs(weights_list[i][a] - weights_list[j][a]) for a in attrs))
    return float(np.mean(dists)) if dists else 0.0


def _select_stability_tasks() -> List[Any]:
    by_diff: Dict[str, List[Any]] = {"easy": [], "medium": [], "hard": []}
    for task in CLOUD_IAAS_TASKS:
        if task.tier in by_diff and len(by_diff[task.tier]) < 2:
            by_diff[task.tier].append(task)
    return by_diff["easy"] + by_diff["medium"] + by_diff["hard"]


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4 Cloud IaaS Tier 2 Stability Check.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--n-repeats", type=int, default=None)
    parser.add_argument("--temperatures", type=str, default=None)
    parser.add_argument("--runs-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    temps = (
        [float(t.strip()) for t in args.temperatures.split(",") if t.strip()]
        if args.temperatures is not None
        else [float(t) for t in cfg.stability.stability_temperatures]
    )
    n_repeats = args.n_repeats if args.n_repeats is not None else (
        cfg.stability.dry_run_repeats if args.dry_run else cfg.stability.stability_repeats
    )

    norm_df, is_synth = load_cloud_iaas_normalized(cfg.paths.data_dir)
    if is_synth:
        raise RuntimeError("Refusing to run Stage 4 stability on synthetic data")

    pool = sample_cloud_iaas_pool(
        norm_df,
        n=cfg.cloud_iaas.pool_size,
        seed=cfg.cloud_iaas.seed + cfg.eval.test_seed_offset,
    )
    attrs = CLOUD_IAAS_ATTRIBUTE_COLUMNS
    archetypes = cfg.cloud_iaas.cloud_iaas_archetypes or DEFAULT_CLOUD_IAAS_ARCHETYPES
    seen_archetypes = {k: v for k, v in archetypes.items() if k in CLOUD_IAAS_TASK_PROFILE_BY_KEY}
    tasks = _select_stability_tasks()[:2] if args.dry_run else _select_stability_tasks()

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for temp in temps:
            if args.dry_run:
                w_eq = {c: 1.0 / len(attrs) for c in attrs}
                backend: Any = MockBackend(
                    fixed_response=json.dumps({"weights": w_eq, "strategy": "weighted_sum", "justification": "dry_run"})
                )
            else:
                backend = build_backend_from_config(replace(cfg.llm, temperature=temp), rate_limit=cfg.rate_limit)

            ctrl = AgentController(
                backend=backend,
                attribute_cols=attrs,
                memory_path=tmp_dir / f"mem_{temp}.jsonl",
                tool_menu=tuple(cfg.agent.tool_menu),
                k_memory=cfg.agent.k_memory,
                reasoning_strategy=DirectWeightReasoner(archetypes=seen_archetypes),
            )
            for task in tasks:
                res = run_stability_protocol(
                    ctrl,
                    task.description,
                    pool,
                    n_repeats=n_repeats,
                    strategy_override="weighted_sum",
                )
                disagree = float(stability(res.top_service_ids))
                rows.append(
                    {
                        "temperature": temp,
                        "task_key": task.task_key,
                        "difficulty": task.tier,
                        "n_repeats": n_repeats,
                        "top1_agreement": round(1.0 - disagree, 6),
                        "service_disagreement": round(disagree, 6),
                        "mean_pairwise_l1": round(_mean_pairwise_l1(res.weights_list, attrs), 6),
                        "weight_variance": round(float(res.weight_variance), 6),
                        "is_synthetic_data": False,
                    }
                )

    runs_dir = Path(args.runs_dir) if args.runs_dir else Path(cfg.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    out_path = runs_dir / "cloud_iaas_stability.csv"
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    print("\n=== Stage 4 Cloud IaaS Stability ===")
    print(tabulate(df, headers="keys", tablefmt="github", showindex=False))
    print(f"Saved: {out_path} (synthetic_rows={int(df['is_synthetic_data'].sum())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
