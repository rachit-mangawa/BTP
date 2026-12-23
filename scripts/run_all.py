#!/usr/bin/env python3
"""One-click full experiment pipeline runner (Stages 0-4 + figures/tables).

Runs preflight checks (config validation, API key check, pytest suite) before
executing scripts/00 through scripts/08 and scripts.analysis.stage_figures
in order, stopping immediately on any failure.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from _bootstrap import ensure_requirements, resolve_python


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


def _preflight(cfg_path: Path, skip_tests: bool, dry_run: bool = False) -> tuple[str, Any]:
    py = ensure_requirements(resolve_python())
    from scripts.config import load_config

    if not cfg_path.exists():
        raise RuntimeError(f"Config file not found: {cfg_path}")
    cfg = load_config(cfg_path)
    print(f"[OK] Loaded config: {cfg_path}")

    t1_backend = str(getattr(cfg.cascade, "tier1_backend", "gemini_decision")).lower()
    llm_provider = str(getattr(cfg.llm, "provider", "")).lower()
    needs_gemini = (t1_backend == "gemini_decision") or (llm_provider == "gemini")
    if not dry_run and needs_gemini:
        dotenv_keys = _load_dotenv_keys(PROJECT_ROOT / ".env")
        gemini_key = os.environ.get("GEMINI_API_KEY") or dotenv_keys.get("GEMINI_API_KEY", "")
        if not gemini_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set in environment or .env. "
                "Configure .env (see .env.example) before running the full live pipeline, "
                "or pass --dry-run for offline verification."
            )
        print("[OK] API key preflight passed (GEMINI_API_KEY present)")
    elif not dry_run:
        print(f"[OK] Local/non-Gemini backend preflight passed (tier1={t1_backend}, llm={llm_provider})")

    if not skip_tests:
        _run_step("Preflight: pytest suite", [py, "-m", "pytest", "-q"])
    return py, cfg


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
    parser.add_argument("--dry-run", action="store_true", help="Run all stages offline using local mock/dry-run models.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip running pytest during preflight.")
    parser.add_argument("--force", action="store_true", help="Re-run steps even if their output files already exist.")
    parser.add_argument(
        "--from-step",
        default="00",
        choices=["00", "01", "02", "03", "04", "05", "06", "07", "08", "figures"],
        help="Start execution from a specific pipeline step (default: 00).",
    )
    args = parser.parse_args()

    cfg_path = (PROJECT_ROOT / args.config).resolve()
    py, cfg = _preflight(cfg_path, skip_tests=args.skip_tests, dry_run=args.dry_run)

    if args.dry_run:
        smoke_base = (PROJECT_ROOT / cfg.paths.smoke_dir).resolve()
        runs_dir = str(smoke_base / "runs")
        tables_dir = str(smoke_base / "tables")
        figures_dir = str(smoke_base / "figures")
        locked_params = str(smoke_base / "runs" / "locked_params.json")
        t1_cache = str(smoke_base / "cache" / "tier1_decision_cache.jsonl")
        t2_cache = str(smoke_base / "cache" / "tier2_llm_cache.jsonl")
        for d in (runs_dir, tables_dir, figures_dir, str(smoke_base / "cache")):
            Path(d).mkdir(parents=True, exist_ok=True)
        all_steps: list[tuple[str, str, list[str]]] = [
            ("00", "00_prepare_data", [py, str(PROJECT_ROOT / "scripts" / "00_prepare_data.py"), "--config", args.config, "--verify-only"]),
            ("01", "01_local_baselines", [py, str(PROJECT_ROOT / "scripts" / "01_local_baselines.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir]),
            ("02", "02_tier1_classifier", [py, str(PROJECT_ROOT / "scripts" / "02_tier1_classifier.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir]),
            ("03", "03_ungated_cache", [py, str(PROJECT_ROOT / "scripts" / "03_ungated_cache.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir]),
            ("04", "04_calibrate_crc", [py, str(PROJECT_ROOT / "scripts" / "04_calibrate_crc.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir, "--t1-cache", t1_cache, "--t2-cache", t2_cache]),
            ("05", "05_eval_cascade", [py, str(PROJECT_ROOT / "scripts" / "05_eval_cascade.py"), "--config", args.config, "--dry-run", "--n-stream-seeds", "1", "--runs-dir", runs_dir, "--tables-dir", tables_dir, "--locked-params", locked_params, "--t1-cache", t1_cache, "--t2-cache", t2_cache]),
            ("06", "06_eval_stress", [py, str(PROJECT_ROOT / "scripts" / "06_eval_stress.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir, "--locked-params", locked_params, "--t1-cache", t1_cache, "--t2-cache", t2_cache]),
            ("07", "07_eval_drift", [py, str(PROJECT_ROOT / "scripts" / "07_eval_drift.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir, "--locked-params", locked_params, "--t1-cache", t1_cache, "--t2-cache", t2_cache]),
            ("08", "08_eval_stability", [py, str(PROJECT_ROOT / "scripts" / "08_eval_stability.py"), "--config", args.config, "--dry-run", "--runs-dir", runs_dir]),
            ("figures", "stage_figures", [py, "-m", "scripts.analysis.stage_figures", "--config", args.config, "--runs-dir", runs_dir, "--figures-dir", figures_dir, "--tables-dir", tables_dir, "--paper-figures-dir", figures_dir, "--paper-tables-dir", tables_dir]),
        ]
    else:
        all_steps = [
            ("00", "00_prepare_data", [py, str(PROJECT_ROOT / "scripts" / "00_prepare_data.py"), "--config", args.config]),
            ("01", "01_local_baselines", [py, str(PROJECT_ROOT / "scripts" / "01_local_baselines.py"), "--config", args.config]),
            ("02", "02_tier1_classifier", [py, str(PROJECT_ROOT / "scripts" / "02_tier1_classifier.py"), "--config", args.config]),
            ("03", "03_ungated_cache", [py, str(PROJECT_ROOT / "scripts" / "03_ungated_cache.py"), "--config", args.config]),
            ("04", "04_calibrate_crc", [py, str(PROJECT_ROOT / "scripts" / "04_calibrate_crc.py"), "--config", args.config]),
            ("05", "05_eval_cascade", [py, str(PROJECT_ROOT / "scripts" / "05_eval_cascade.py"), "--config", args.config]),
            ("06", "06_eval_stress", [py, str(PROJECT_ROOT / "scripts" / "06_eval_stress.py"), "--config", args.config]),
            ("07", "07_eval_drift", [py, str(PROJECT_ROOT / "scripts" / "07_eval_drift.py"), "--config", args.config]),
            ("08", "08_eval_stability", [py, str(PROJECT_ROOT / "scripts" / "08_eval_stability.py"), "--config", args.config]),
            ("figures", "stage_figures", [py, "-m", "scripts.analysis.stage_figures", "--config", args.config]),
        ]

    order = [s[0] for s in all_steps]
    start_idx = order.index(args.from_step)

    live_runs = (PROJECT_ROOT / cfg.paths.runs_dir).resolve()
    live_data = (PROJECT_ROOT / cfg.paths.data_dir / "processed").resolve()
    expected_outputs: dict[str, list[Path]] = {
        "00": [live_data / "manifest.json", live_data / "cloud_iaas.parquet"],
        "01": [live_runs / "stage1_cloud_iaas_baselines.csv", live_runs / "stage1_mcdm_gate.csv", live_runs / "stage1_cloud_iaas_embedder_ablation.csv"],
        "02": [live_runs / "stage2_cloud_iaas_decision_only.csv"],
        "03": [live_runs / "stage3_cloud_iaas_indexer_decision.csv"],
        "04": [live_runs / "calibration_grid.csv", live_runs / "locked_params.json"],
        "05": [live_runs / "cloud_iaas_test.csv", live_runs / "summary.json", live_runs / "model_sweep.csv", live_runs / "paraphrase_ablation.csv"],
        "06": [live_runs / "scalability.csv", live_runs / "missingness.csv", live_runs / "online_stream.csv", live_runs / "threshold_grid.csv"],
        "07": [live_runs / "wsdream2_real_drift.csv"],
        "08": [live_runs / "cloud_iaas_stability.csv"],
    }

    t_total = time.perf_counter()
    for step_key, label, cmd in all_steps[start_idx:]:
        outs = expected_outputs.get(step_key)
        if not args.dry_run and not args.force and outs and all(p.exists() and p.stat().st_size > 0 for p in outs):
            print(f"\n[SKIP] {label} (outputs already exist; pass --force to re-run)")
            continue
        _run_step(label, cmd)

    print(f"\nFull pipeline completed successfully in {time.perf_counter() - t_total:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
