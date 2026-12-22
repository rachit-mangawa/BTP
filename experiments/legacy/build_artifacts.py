#!/usr/bin/env python3
"""Regenerate all paper-ready tables and publication figures from results/."""
from __future__ import annotations

import argparse
from pathlib import Path

from cascade_qos.analysis.figures import build_all_figures
from cascade_qos.analysis.tables import build_all_tables
from cascade_qos.config import load_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    runs_dir = Path(cfg.paths.runs_dir)
    tables_dir = Path(cfg.paths.tables_dir)
    figures_dir = Path(cfg.paths.figures_dir)
    for d in (runs_dir, tables_dir, figures_dir):
        d.mkdir(parents=True, exist_ok=True)

    tables = build_all_tables(runs_dir, tables_dir, allow_synthetic=args.allow_synthetic, pricing=cfg.pricing)
    figs = build_all_figures(
        runs_dir,
        tables_dir,
        figures_dir,
        show_titles=cfg.figures.show_titles,
        dpi=cfg.figures.dpi,
        formats=tuple(cfg.figures.formats),
        pricing=cfg.pricing,
    )
    print("Tables:", {k: [p.name for p in v] for k, v in tables.items()})
    print("Figures:", [p.name for p in figs])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
