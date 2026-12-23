from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import pandas as pd

from scripts.analysis import stage_plots
from scripts.config import load_config

from scripts.analysis.paper_figures import (
    _pareto_points,
    _place_margin_labels,
    _prepare_core4_frames,
    plot_paper_fig1a_progression_hit_rate,
    plot_paper_fig1b_progression_regret,
    plot_paper_fig2a_pareto_cost_accuracy,
    plot_paper_fig2b_pareto_latency_regret,
    plot_paper_fig3a_calibration_reliability,
    plot_paper_fig3b_crc_cache_safety,
    plot_paper_fig4a_paraphrase_hit_rate,
    plot_paper_fig4b_paraphrase_savings,
    plot_paper_fig5_wsdream2_real_drift,
    plot_paper_fig6_scalability,
    plot_paper_fig7_missingness,
    plot_paper_fig8_online_stream,
)
from scripts.analysis.paper_tables import (
    export_no_query_untouched_table,
    export_paper_tables,
    export_stage_tables,
)
from scripts.analysis.stage_plots import (
    CORE4_COLORS,
    CORE4_LABELS,
    CORE4_MARKERS,
    CORE4_ORDER,
    METHOD_LABELS,
    OKABE_ITO,
    PAPER_LABELS,
    PAPER_MARKERS,
    PAPER_PALETTE,
    _apply_paper_style,
    _panel_tag,
    _save_fig,
    _style_ax,
    plot_s1_difficulty_degradation,
    plot_s1_task_method_heatmap,
    plot_s2_decision_vs_local,
    plot_s3_indexer_plus_decision,
    plot_s4_calibration_pareto,
    plot_s4_full_progression,
    plot_s4_wsdream2_real_drift,
)

__all__ = [
    "CORE4_COLORS",
    "CORE4_LABELS",
    "CORE4_MARKERS",
    "CORE4_ORDER",
    "METHOD_LABELS",
    "OKABE_ITO",
    "PAPER_LABELS",
    "PAPER_MARKERS",
    "PAPER_PALETTE",
    "_apply_paper_style",
    "_panel_tag",
    "_pareto_points",
    "_place_margin_labels",
    "_prepare_core4_frames",
    "_save_fig",
    "_style_ax",
    "build_paper_artifacts",
    "build_stage_artifacts",
    "export_no_query_untouched_table",
    "export_paper_tables",
    "export_stage_tables",
    "main",
    "plot_paper_fig1a_progression_hit_rate",
    "plot_paper_fig1b_progression_regret",
    "plot_paper_fig2a_pareto_cost_accuracy",
    "plot_paper_fig2b_pareto_latency_regret",
    "plot_paper_fig3a_calibration_reliability",
    "plot_paper_fig3b_crc_cache_safety",
    "plot_paper_fig4a_paraphrase_hit_rate",
    "plot_paper_fig4b_paraphrase_savings",
    "plot_paper_fig5_wsdream2_real_drift",
    "plot_paper_fig6_scalability",
    "plot_paper_fig7_missingness",
    "plot_paper_fig8_online_stream",
    "plot_s1_difficulty_degradation",
    "plot_s1_task_method_heatmap",
    "plot_s2_decision_vs_local",
    "plot_s3_indexer_plus_decision",
    "plot_s4_calibration_pareto",
    "plot_s4_full_progression",
    "plot_s4_wsdream2_real_drift",
]


def build_stage_artifacts(
    runs_dir: Path | str = "results/runs",
    figures_dir: Path | str = "results/figures",
    tables_dir: Path | str = "results/tables",
    dpi: int = 300,
) -> Tuple[List[Path], List[Path]]:
    r_dir = Path(runs_dir)
    f_dir = Path(figures_dir)
    t_dir = Path(tables_dir)

    s1_p = r_dir / "stage1_cloud_iaas_baselines.csv"
    s2_p = r_dir / "stage2_cloud_iaas_decision_only.csv"
    s3_p = r_dir / "stage3_cloud_iaas_indexer_decision.csv"
    has_stages_1_3 = s1_p.exists() and s2_p.exists() and s3_p.exists()

    figs: List[Path] = []
    tables: List[Path] = []
    s1_df = pd.read_csv(s1_p) if s1_p.exists() else None
    s2_df = pd.read_csv(s2_p) if s2_p.exists() else None
    s3_df = pd.read_csv(s3_p) if s3_p.exists() else None
    if has_stages_1_3 and s1_df is not None and s2_df is not None and s3_df is not None:
        gate_p = r_dir / "stage1_mcdm_gate.csv"
        s1_gate_df = pd.read_csv(gate_p) if gate_p.exists() else None
        for name, df in (("stage1", s1_df), ("stage2", s2_df), ("stage3", s3_df)):
            if "is_synthetic_data" in df.columns and bool(df["is_synthetic_data"].any()):
                raise RuntimeError(f"{name} contains synthetic rows")

        figs.extend(plot_s1_difficulty_degradation(s1_df, f_dir, dpi=dpi))
        figs.extend(plot_s1_task_method_heatmap(s1_df, f_dir, dpi=dpi))
        figs.extend(plot_s2_decision_vs_local(s1_df, s2_df, f_dir, dpi=dpi))
        figs.extend(plot_s3_indexer_plus_decision(s3_df, f_dir, dpi=dpi))
        tables = export_stage_tables(s1_df, s1_gate_df, s2_df, s3_df, t_dir)

    cal_p = r_dir / "calibration_grid.csv"
    lock_p = r_dir / "locked_params.json"
    s4_p = r_dir / "cloud_iaas_test.csv"
    drift_p = r_dir / "wsdream2_real_drift.csv"

    if cal_p.exists() and lock_p.exists():
        cal_df = pd.read_csv(cal_p)
        locked = json.loads(lock_p.read_text(encoding="utf-8"))
        figs.extend(plot_s4_calibration_pareto(cal_df, locked, f_dir, dpi=dpi))
    if s4_p.exists():
        s4_df = pd.read_csv(s4_p)
        if "is_synthetic_data" in s4_df.columns and bool(s4_df["is_synthetic_data"].any()):
            raise RuntimeError("cloud_iaas_test contains synthetic rows")
        if has_stages_1_3 and s1_df is not None and s2_df is not None and s3_df is not None:
            figs.extend(plot_s4_full_progression(s1_df, s2_df, s3_df, s4_df, f_dir, dpi=dpi))
    if drift_p.exists():
        dr_df = pd.read_csv(drift_p)
        if "is_synthetic_data" in dr_df.columns and bool(dr_df["is_synthetic_data"].any()):
            raise RuntimeError("wsdream2_real_drift contains synthetic rows")
        figs.extend(plot_s4_wsdream2_real_drift(dr_df, f_dir, dpi=dpi))

    return figs, tables


def build_paper_artifacts(
    runs_dir: Path | str = "results/runs",
    figures_dir: Path | str = "results/figures",
    tables_dir: Path | str = "results/tables",
    dpi: int = 300,
) -> Tuple[List[Path], List[Path]]:
    r_dir, f_dir, t_dir = Path(runs_dir), Path(figures_dir), Path(tables_dir)
    s1_p = r_dir / "stage1_cloud_iaas_baselines.csv"
    s1_abl_p = r_dir / "stage1_cloud_iaas_embedder_ablation.csv"
    s2_p = r_dir / "stage2_cloud_iaas_decision_only.csv"
    s3_p = r_dir / "stage3_cloud_iaas_indexer_decision.csv"
    s1_df = pd.read_csv(s1_p) if s1_p.exists() else None
    s1_abl = pd.read_csv(s1_abl_p) if s1_abl_p.exists() else pd.DataFrame()
    s2_df = pd.read_csv(s2_p) if s2_p.exists() else None
    s3_df = pd.read_csv(s3_p) if s3_p.exists() else None

    cal_df = pd.read_csv(r_dir / "calibration_grid.csv")
    s4_df = pd.read_csv(r_dir / "cloud_iaas_test.csv")
    para_df = pd.read_csv(r_dir / "paraphrase_ablation.csv")
    dr_p = r_dir / "wsdream2_real_drift.csv"
    dr_df = pd.read_csv(dr_p) if dr_p.exists() else pd.DataFrame()
    locked = json.loads((r_dir / "locked_params.json").read_text(encoding="utf-8"))
    heldout_cal = json.loads((r_dir / "heldout_calibration.json").read_text(encoding="utf-8"))
    sig_p = t_dir / "significance_tests.json"
    sig_tests = json.loads(sig_p.read_text(encoding="utf-8")) if sig_p.exists() else {}
    sum_p = r_dir / "summary.json"
    stage4_summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
    fb_summary = stage4_summary.get("fallback_summary", {}) if isinstance(stage4_summary, dict) else {}
    stab_p = r_dir / "cloud_iaas_stability.csv"
    stab_df = pd.read_csv(stab_p) if stab_p.exists() else None
    sc_p = r_dir / "scalability.csv"
    sc_df = pd.read_csv(sc_p) if sc_p.exists() else None
    miss_p = r_dir / "missingness.csv"
    miss_df = pd.read_csv(miss_p) if miss_p.exists() else None
    onl_p = r_dir / "online_stream.csv"
    onl_df = pd.read_csv(onl_p) if onl_p.exists() else None

    opt_checks = (
        ("scalability", sc_df),
        ("missingness", miss_df),
        ("online_stream", onl_df),
    )
    for name, df in (
        ("stage1", s1_df),
        ("stage1_abl", s1_abl if not s1_abl.empty else None),
        ("stage2", s2_df),
        ("stage3", s3_df),
        ("calibration_grid", cal_df),
        ("cloud_iaas_test", s4_df),
        ("paraphrase_ablation", para_df),
        ("wsdream2_real_drift", dr_df),
        *opt_checks,
    ):
        if df is not None and "is_synthetic_data" in df.columns and bool(df["is_synthetic_data"].any()):
            raise RuntimeError(f"{name} contains synthetic rows")

    test_seeds = sorted(int(s) for s in s4_df["pool_seed"].unique())
    has_stages_1_3 = s1_df is not None and s2_df is not None and s3_df is not None
    core4 = _prepare_core4_frames(s1_df, s2_df, s3_df, s4_df, test_seeds=test_seeds) if has_stages_1_3 else {}

    figs: List[Path] = []
    if core4:
        figs.extend(plot_paper_fig1a_progression_hit_rate(core4, f_dir, dpi=dpi))
        figs.extend(plot_paper_fig1b_progression_regret(core4, f_dir, dpi=dpi))
        figs.extend(plot_paper_fig2a_pareto_cost_accuracy(core4, s4_df, f_dir, dpi=dpi))
        figs.extend(plot_paper_fig2b_pareto_latency_regret(core4, s4_df, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig3a_calibration_reliability(heldout_cal, f_dir, dpi=dpi))
    if s3_df is not None:
        figs.extend(plot_paper_fig3b_crc_cache_safety(locked, cal_df, s3_df, s4_df, test_seeds, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig4a_paraphrase_hit_rate(s4_df, para_df, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig4b_paraphrase_savings(para_df, f_dir, dpi=dpi))
    if not dr_df.empty:
        figs.extend(plot_paper_fig5_wsdream2_real_drift(dr_df, f_dir, dpi=dpi))
    if sc_df is not None and not sc_df.empty:
        figs.extend(plot_paper_fig6_scalability(sc_df, f_dir, dpi=dpi))
    if miss_df is not None and not miss_df.empty:
        figs.extend(plot_paper_fig7_missingness(miss_df, f_dir, dpi=dpi))
    if onl_df is not None and not onl_df.empty:
        figs.extend(plot_paper_fig8_online_stream(onl_df, f_dir, dpi=dpi))
    tables = export_paper_tables(
        core4,
        s1_abl,
        s4_df,
        para_df,
        dr_df,
        locked,
        heldout_cal,
        sig_tests,
        stab_df,
        fb_summary,
        t_dir,
        stage4_summary=stage4_summary,
        sc_df=sc_df,
        miss_df=miss_df,
        onl_df=onl_df,
    )
    return figs, tables


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Stage 1-4 and Paper figures and tables.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--runs-dir", default=None)
    parser.add_argument("--figures-dir", default=None)
    parser.add_argument("--tables-dir", default=None)
    parser.add_argument("--paper-figures-dir", default=None)
    parser.add_argument("--paper-tables-dir", default=None)
    parser.add_argument("--dpi", type=int, default=None)
    parser.add_argument("--formats", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    runs_dir = args.runs_dir or cfg.paths.runs_dir
    figures_dir = args.figures_dir or cfg.paths.figures_dir
    tables_dir = args.tables_dir or cfg.paths.tables_dir
    paper_figures_dir = args.paper_figures_dir or cfg.paths.figures_dir
    paper_tables_dir = args.paper_tables_dir or cfg.paths.tables_dir
    dpi = args.dpi if args.dpi is not None else cfg.figures.dpi
    if args.formats is not None:
        stage_plots.set_default_formats([f.strip() for f in args.formats.split(",") if f.strip()])
    elif cfg.figures.formats:
        stage_plots.set_default_formats(cfg.figures.formats)

    figs, tables = build_stage_artifacts(
        runs_dir=runs_dir,
        figures_dir=figures_dir,
        tables_dir=tables_dir,
        dpi=dpi,
    )
    p_figs, p_tables = build_paper_artifacts(
        runs_dir=runs_dir,
        figures_dir=paper_figures_dir,
        tables_dir=paper_tables_dir,
        dpi=dpi,
    )
    print("Generated stage figures:", [str(p) for p in figs])
    print("Generated stage tables:", [str(p) for p in tables])
    print("Generated paper figures:", [str(p) for p in p_figs])
    print("Generated paper tables:", [str(p) for p in p_tables])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
