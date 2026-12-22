#!/usr/bin/env python3
"""One-click preflight & isolated small-scale smoke pipeline.

Runs preflight checks (config load, dataset verification, pytest) followed by
an offline --dry-run Stage 4 pipeline writing strictly into results/smoke/
so small verification runs never mix with full experiment results.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from cascade_qos.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_step(label: str, cmd: list[str]) -> None:
    print(f"\n=== [{label}] ===")
    print("+", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{label}' failed with exit code {proc.returncode} after {elapsed:.1f}s")
    print(f"[OK] {label} ({elapsed:.1f}s)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file.")
    parser.add_argument(
        "--smoke-dir",
        default="results/smoke",
        help="Isolated output directory for smoke artifacts (never touches results/runs).",
    )
    parser.add_argument("--skip-tests", action="store_true", help="Skip running pytest during preflight.")
    parser.add_argument("--keep-existing", action="store_true", help="Do not clean smoke-dir before running.")
    args = parser.parse_args()

    cfg_path = (PROJECT_ROOT / args.config).resolve()
    if not cfg_path.exists():
        print(f"ERROR: Config file not found: {cfg_path}", file=sys.stderr)
        return 1
    load_config(cfg_path)
    print(f"[OK] Loaded config: {cfg_path}")

    smoke_dir = (PROJECT_ROOT / args.smoke_dir).resolve()
    runs_dir = smoke_dir / "runs"
    cache_dir = smoke_dir / "cache"
    tables_dir = smoke_dir / "tables" / "paper"
    if smoke_dir.exists() and not args.keep_existing:
        shutil.rmtree(smoke_dir)
    for d in (runs_dir, cache_dir, tables_dir):
        d.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    t1_cache = str(cache_dir / "tier1_decision_cache.jsonl")
    t2_cache = str(cache_dir / "tier2_llm_cache.jsonl")
    locked_params = str(runs_dir / "stage4_locked_params.json")

    steps: list[tuple[str, list[str]]] = [
        (
            "Preflight: verify datasets",
            [py, str(PROJECT_ROOT / "scripts" / "00_prepare_data.py"), "--config", args.config, "--verify-only"],
        ),
    ]
    if not args.skip_tests:
        steps.append(("Preflight: pytest suite", [py, "-m", "pytest", "-q"]))

    steps.extend([
        (
            "Smoke: 04_calibrate_crc (--dry-run)",
            [
                py,
                str(PROJECT_ROOT / "scripts" / "04_calibrate_crc.py"),
                "--config",
                args.config,
                "--dry-run",
                "--n-pools",
                "2",
                "--runs-dir",
                str(runs_dir),
                "--t1-cache",
                t1_cache,
                "--t2-cache",
                t2_cache,
            ],
        ),
        (
            "Smoke: 05_eval_cascade (--dry-run)",
            [
                py,
                str(PROJECT_ROOT / "scripts" / "05_eval_cascade.py"),
                "--config",
                args.config,
                "--dry-run",
                "--n-pools",
                "2",
                "--n-stream-seeds",
                "1",
                "--runs-dir",
                str(runs_dir),
                "--tables-dir",
                str(tables_dir),
                "--locked-params",
                locked_params,
                "--t1-cache",
                t1_cache,
                "--t2-cache",
                t2_cache,
            ],
        ),
        (
            "Smoke: 06_eval_stress (--dry-run)",
            [
                py,
                str(PROJECT_ROOT / "scripts" / "06_eval_stress.py"),
                "--config",
                args.config,
                "--dry-run",
                "--runs-dir",
                str(runs_dir),
                "--locked-params",
                locked_params,
                "--t1-cache",
                t1_cache,
                "--t2-cache",
                t2_cache,
            ],
        ),
        (
            "Smoke: 07_eval_drift (--dry-run)",
            [
                py,
                str(PROJECT_ROOT / "scripts" / "07_eval_drift.py"),
                "--config",
                args.config,
                "--dry-run",
                "--n-trials",
                "1",
                "--n-rounds",
                "5",
                "--runs-dir",
                str(runs_dir),
                "--locked-params",
                locked_params,
                "--t1-cache",
                t1_cache,
                "--t2-cache",
                t2_cache,
            ],
        ),
        (
            "Smoke: 08_eval_stability (--dry-run)",
            [
                py,
                str(PROJECT_ROOT / "scripts" / "08_eval_stability.py"),
                "--config",
                args.config,
                "--dry-run",
                "--n-repeats",
                "2",
                "--runs-dir",
                str(runs_dir),
            ],
        ),
    ])

    t_total = time.perf_counter()
    for label, cmd in steps:
        _run_step(label, cmd)

    print(f"\nAll {len(steps)} smoke checks passed in {time.perf_counter() - t_total:.1f}s.")
    print(f"Isolated smoke artifacts written to: {smoke_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
