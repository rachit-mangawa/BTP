#!/usr/bin/env python3
"""One-click full experiment pipeline runner (Stages 0-4 + figures/tables).

Runs preflight checks (config validation, API key check, pytest suite) before
executing scripts/00 through scripts/08 and cascade_qos.analysis.stage_figures
in order, stopping immediately on any failure.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from cascade_qos.config import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv_keys(dotenv_path: Path) -> dict[str, str]:
    keys: dict[str, str] = {}
    if not dotenv_path.exists():
        return keys
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        keys[k.strip()] = v.strip().strip('"').strip("'")
    return keys


def _preflight(cfg_path: Path, skip_tests: bool) -> None:
    if not cfg_path.exists():
        raise RuntimeError(f"Config file not found: {cfg_path}")
    load_config(cfg_path)
    print(f"[OK] Loaded config: {cfg_path}")

    dotenv_keys = _load_dotenv_keys(PROJECT_ROOT / ".env")
    gemini_key = os.environ.get("GEMINI_API_KEY") or dotenv_keys.get("GEMINI_API_KEY", "")
    if not gemini_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in environment or .env. "
            "Configure .env (see .env.example) before running the full live pipeline, "
            "or run scripts/run_smoke.py for offline verification."
        )
    print("[OK] API key preflight passed (GEMINI_API_KEY present)")

    if not skip_tests:
        _run_step("Preflight: pytest suite", [sys.executable, "-m", "pytest", "-q"])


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
    parser.add_argument("--skip-tests", action="store_true", help="Skip running pytest during preflight.")
    parser.add_argument(
        "--from-step",
        default="00",
        choices=["00", "01", "02", "03", "04", "05", "06", "07", "08", "figures"],
        help="Start execution from a specific pipeline step (default: 00).",
    )
    args = parser.parse_args()

    cfg_path = (PROJECT_ROOT / args.config).resolve()
    _preflight(cfg_path, skip_tests=args.skip_tests)

    py = sys.executable
    all_steps: list[tuple[str, str, list[str]]] = [
        ("00", "00_prepare_data", [py, str(PROJECT_ROOT / "scripts" / "00_prepare_data.py"), "--config", args.config]),
        ("01", "01_local_baselines", [py, str(PROJECT_ROOT / "scripts" / "01_local_baselines.py"), "--config", args.config]),
        ("02", "02_tier1_classifier", [py, str(PROJECT_ROOT / "scripts" / "02_tier1_classifier.py"), "--config", args.config]),
        ("03", "03_ungated_cache", [py, str(PROJECT_ROOT / "scripts" / "03_ungated_cache.py"), "--config", args.config]),
        ("04", "04_calibrate_crc", [py, str(PROJECT_ROOT / "scripts" / "04_calibrate_crc.py"), "--config", args.config]),
        ("05", "05_eval_cascade", [py, str(PROJECT_ROOT / "scripts" / "05_eval_cascade.py"), "--config", args.config]),
        ("06", "06_eval_stress", [py, str(PROJECT_ROOT / "scripts" / "06_eval_stress.py"), "--config", args.config]),
        ("07", "07_eval_drift", [py, str(PROJECT_ROOT / "scripts" / "07_eval_drift.py"), "--config", args.config]),
        ("08", "08_eval_stability", [py, str(PROJECT_ROOT / "scripts" / "08_eval_stability.py"), "--config", args.config]),
        ("figures", "stage_figures", [py, "-m", "cascade_qos.analysis.stage_figures"]),
    ]

    order = [s[0] for s in all_steps]
    start_idx = order.index(args.from_step)

    t_total = time.perf_counter()
    for _, label, cmd in all_steps[start_idx:]:
        _run_step(label, cmd)

    print(f"\nFull pipeline completed successfully in {time.perf_counter() - t_total:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
