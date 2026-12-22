from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from cascade_qos.config import PricingConfig
from cascade_qos.eval.metrics import (
    bootstrap_ci,
    expected_calibration_error,
    tier_traffic_split,
)
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS

INK = "#0f172a"
GRID = "#e2e8f0"
CANVAS = "#ffffff"

METHOD_STYLE: Dict[str, Dict[str, str]] = {
    "oracle": {"label": "Oracle", "color": "#000000", "ls": ":", "marker": "*"},
    "global_fixed": {"label": "Global Fixed", "color": "#D55E00", "ls": "-.", "marker": "v"},
    "lookup_table": {"label": "Lookup Table", "color": "#E69F00", "ls": "--", "marker": "s"},
    "random_router": {"label": "Random Router", "color": "#CC79A7", "ls": "--", "marker": "d"},
    "naive_service_id_cache": {"label": "Naive service_id Cache", "color": "#999999", "ls": ":", "marker": "x"},
    "agent_weights_only": {"label": "Agent (Weights Only)", "color": "#009E73", "ls": "-.", "marker": "^"},
    "agent_full": {"label": "Agent Full", "color": "#0072B2", "ls": "-", "marker": "D"},
    "cascade": {"label": "3-Tier Cascade", "color": "#56B4E9", "ls": "-", "marker": "o"},
    "cascade_laya": {"label": "Cascade (Laya)", "color": "#009E73", "ls": "-", "marker": "P"},
    "cascade_gemini": {"label": "Cascade (Gemini Decision 1)", "color": "#56B4E9", "ls": "-", "marker": "o"},
    "mcdm_only": {"label": "Step 4 MCDM Only", "color": "#009E73", "ls": "--", "marker": "^"},
}

TIER_COLORS = {"index": "#009E73", "laya": "#E69F00", "llm": "#0072B2"}
TIER_LABELS = {"index": "Tier 0 (Index)", "laya": "Tier 1 (System 1)", "llm": "Tier 2 (LLM)"}
SHORT_ATTR = {
    "response_time": "Resp Time",
    "availability": "Avail",
    "throughput": "Thruput",
    "successability": "Success",
    "reliability": "Reliab",
    "compliance": "Compl",
    "best_practices": "Best Prac",
    "latency": "Latency",
    "documentation": "Docs",
}


def apply_publication_style() -> None:
    sns.set_theme(style="whitegrid")
    matplotlib.rcParams.update({
        "font.size": 10,
        "axes.facecolor": CANVAS,
        "figure.facecolor": CANVAS,
        "savefig.facecolor": CANVAS,
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
    })


def format_latency(val: float, _pos: Optional[int] = None) -> str:
    if val <= 0:
        return "0 ms"
    if val < 1.0:
        ms = val * 1000.0
        return f"{ms:.0f} ms" if ms >= 1.0 else f"{ms:.2f} ms"
    return f"{val:.1f} s" if val < 10.0 else f"{val:.0f} s"


def format_regret(val: float, _pos: Optional[int] = None) -> str:
    if abs(val) < 1e-9:
        return "0"
    if abs(val) < 0.01:
        return f"{val:.3f}"
    return f"{val:.2f}"


def _set_title(target, title: str, show_titles: bool, is_fig: bool = False) -> None:
    if not show_titles:
        return
    if is_fig or isinstance(target, matplotlib.figure.Figure):
        target.suptitle(title, fontsize=12, fontweight="bold")
    else:
        target.set_title(title, fontsize=12, fontweight="bold", pad=10)


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = out_dir / f"{stem}.png"
    for ext in formats:
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return primary


def _style_for(key: str) -> Dict[str, str]:
    return METHOD_STYLE.get(key, {"label": key, "color": "#475569", "ls": "-", "marker": "o"})


def plot_fig01_qos_radar(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    if "achieved_qos_json" not in stable_df.columns or "oracle_qos_json" not in stable_df.columns:
        return None
    preferred = ["financial_transaction", "streaming", "batch_processing", "iot_telemetry_ingestion"]
    avail = [t for t in preferred if t in set(stable_df["task_key"])]
    if len(avail) < 4:
        others = [t for t in stable_df["task_key"].unique() if t not in avail and "_para_" not in str(t)]
        avail = (avail + others)[:4]
    if not avail:
        return None

    attrs = list(QWS_ATTRIBUTE_COLUMNS)
    angles = np.linspace(0, 2 * np.pi, len(attrs), endpoint=False).tolist()
    angles += angles[:1]
    labels = [SHORT_ATTR.get(a, a) for a in attrs]

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.6), subplot_kw={"polar": True}, layout="constrained")
    axes_flat = axes.ravel()
    conds = [c for c in ("cascade", "agent_full", "lookup_table") if c in set(stable_df["condition"])]

    for idx, ax in enumerate(axes_flat):
        if idx >= len(avail):
            ax.set_visible(False)
            continue
        tkey = avail[idx]
        sub_t = stable_df[stable_df["task_key"] == tkey]
        ora_dicts = [json.loads(x) if isinstance(x, str) else x for x in sub_t["oracle_qos_json"].dropna()]
        if ora_dicts:
            ora_vals = [float(np.mean([d[a] for d in ora_dicts])) for a in attrs]
            st_o = _style_for("oracle")
            ax.plot(angles, ora_vals + ora_vals[:1], color=st_o["color"], linestyle=st_o["ls"], linewidth=2.0, label=st_o["label"])
        for cond in conds:
            c_sub = sub_t[sub_t["condition"] == cond]
            dicts = [json.loads(x) if isinstance(x, str) else x for x in c_sub["achieved_qos_json"].dropna()]
            if not dicts:
                continue
            vals = [float(np.mean([d[a] for d in dicts])) for a in attrs]
            st = _style_for(cond)
            ax.plot(angles, vals + vals[:1], color=st["color"], linestyle=st["ls"], linewidth=1.8, label=st["label"])
            ax.fill(angles, vals + vals[:1], color=st["color"], alpha=0.08)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=8)
        ax.set_title(tkey.replace("_", " ").title(), fontsize=11, fontweight="bold", pad=12)

    handles, leg_labels = axes_flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, leg_labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(handles))
    _set_title(fig, "Per-Task 9-Attribute QoS Profile (Achieved vs. Oracle)", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig01_qos_radar", dpi=dpi, formats=formats)


def plot_fig02_tier_traffic_donut(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    cas = stable_df[stable_df["condition"] == "cascade"] if "condition" in stable_df.columns else stable_df
    if len(cas) == 0:
        return None

    cold = cas[cas["pass_kind"] == "cold"]
    warm_para = cas[(cas["pass_kind"] == "warm") & (cas.get("task_kind", "") == "paraphrased")]
    warm = warm_para if len(warm_para) > 0 else cas[cas["pass_kind"] == "warm"]
    panels = [("Cold Pass", cold)]
    if len(warm) > 0:
        panels.append(("Warm-Paraphrased Pass" if len(warm_para) > 0 else "Warm Pass", warm))

    err_df = cas[cas["failure_mode"] != "none"] if "failure_mode" in cas.columns else pd.DataFrame()
    has_err = len(err_df) > 0
    n_cols = len(panels) + (1 if has_err else 0)

    fig, axes = plt.subplots(1, n_cols, figsize=(4.5 * n_cols, 4.4), layout="constrained")
    if n_cols == 1:
        axes = [axes]

    for ax, (ptitle, df_p) in zip(axes[: len(panels)], panels):
        sp = tier_traffic_split(df_p["tier"].tolist())
        vals = [sp["index"], sp["laya"], sp["llm"]]
        colors = [TIER_COLORS["index"], TIER_COLORS["laya"], TIER_COLORS["llm"]]
        lbls = [TIER_LABELS["index"], TIER_LABELS["laya"], TIER_LABELS["llm"]]
        nonzero = [(v, c, l) for v, c, l in zip(vals, colors, lbls) if v > 0]
        if nonzero:
            nv, nc, nl = zip(*nonzero)
            ax.pie(nv, colors=nc, labels=[f"{v:.1f}%" for v in nv], startangle=90, wedgeprops={"width": 0.42, "edgecolor": "white"})
            ax.legend(nl, loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=9)
        ax.set_title(ptitle, fontsize=11, fontweight="bold")

    if has_err:
        ax_e = axes[-1]
        counts = err_df["failure_mode"].value_counts()
        err_colors = ["#D55E00", "#E69F00", "#0072B2", "#CC79A7"][: len(counts)]
        ax_e.pie(counts.values, colors=err_colors, labels=[f"{v}" for v in counts.values], startangle=90, wedgeprops={"width": 0.42, "edgecolor": "white"})
        ax_e.legend([m.replace("_", " ").title() for m in counts.index], loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=9)
        ax_e.set_title("Error Taxonomy", fontsize=11, fontweight="bold")

    _set_title(fig, "Tier Traffic Split (Cold vs. Warm) & Error Taxonomy", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig02_tier_traffic_donut", dpi=dpi, formats=formats)


def plot_fig03_method_comparison_bar(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    if len(stable_df) == 0:
        return None
    kind_map = {"profile": "Seen", "held_out": "Unseen", "paraphrased": "Paraphrased"}
    df = stable_df.copy()
    df["split"] = df["task_kind"].map(lambda k: kind_map.get(k, str(k).title()))
    splits = [s for s in ("Seen", "Unseen", "Paraphrased") if s in set(df["split"])]
    conds = [c for c in ("global_fixed", "lookup_table", "cascade", "agent_full") if c in set(df["condition"])]
    if not splits or not conds:
        return None

    metrics = [("regret", "Mean Regret", False), ("top1_hit", "Top-1 Hit Rate (%)", True)]
    if "ndcg_at_5" in df.columns:
        metrics.append(("ndcg_at_5", "NDCG@5", False))

    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 4.6), layout="constrained")
    if len(metrics) == 1:
        axes = [axes]
    x = np.arange(len(splits))
    w = 0.78 / max(1, len(conds))

    for ax, (col, ylabel, is_pct) in zip(axes, metrics):
        max_v = 0.0
        for i, cond in enumerate(conds):
            means, err_lo, err_hi = [], [], []
            for sp in splits:
                vals = pd.to_numeric(df[(df["split"] == sp) & (df["condition"] == cond)][col], errors="coerce").dropna().tolist()
                if is_pct:
                    vals = [v * 100.0 for v in vals]
                ci = bootstrap_ci(vals, n_resamples=200, seed=42) if vals else bootstrap_ci([0.0], n_resamples=10, seed=42)
                means.append(ci.mean)
                err_lo.append(max(0.0, ci.mean - ci.lower))
                err_hi.append(max(0.0, ci.upper - ci.mean))
            max_v = max(max_v, max((m + h for m, h in zip(means, err_hi)), default=0.0))
            st = _style_for(cond)
            offset = (i - (len(conds) - 1) / 2.0) * w
            cont = ax.bar(x + offset, means, width=w, yerr=[err_lo, err_hi], capsize=3, color=st["color"], label=st["label"])
            fmt = "%.0f%%" if is_pct else "%.3f"
            ax.bar_label(cont, padding=3, fmt=fmt, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(splits)
        ax.set_xlabel("Task Split")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(max_v * 1.25, 1.0 if is_pct else 0.05))
        if not is_pct and col == "regret":
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_regret))
        sns.despine(ax=ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(handles))
    _set_title(fig, "Method Comparison Across Task Splits (95% Bootstrap CI)", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig03_method_comparison_bar", dpi=dpi, formats=formats)


def plot_fig04_per_task_accuracy_bar(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    df = stable_df[stable_df["task_kind"] != "paraphrased"] if "task_kind" in stable_df.columns else stable_df
    conds = [c for c in ("lookup_table", "cascade", "agent_full") if c in set(df["condition"])]
    tasks = sorted(df["task_key"].unique().tolist())
    if not conds or not tasks:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, max(4.5, 0.45 * len(tasks))), sharey=True, layout="constrained")
    y = np.arange(len(tasks))
    h = 0.78 / len(conds)

    for i, cond in enumerate(conds):
        hits, regs = [], []
        for tk in tasks:
            sub = df[(df["task_key"] == tk) & (df["condition"] == cond)]
            hits.append(float(sub["top1_hit"].mean() * 100.0) if len(sub) else 0.0)
            regs.append(float(sub["regret"].mean()) if len(sub) else 0.0)
        st = _style_for(cond)
        off = (i - (len(conds) - 1) / 2.0) * h
        c1 = ax1.barh(y + off, hits, height=h, color=st["color"], label=st["label"])
        c2 = ax2.barh(y + off, regs, height=h, color=st["color"], label=st["label"])
        ax1.bar_label(c1, padding=3, fmt="%.0f%%", fontsize=8)
        ax2.bar_label(c2, padding=3, fmt="%.3f", fontsize=8)

    ax1.set_yticks(y)
    ax1.set_yticklabels([t.replace("_", " ").title() for t in tasks])
    ax1.set_xlabel("Top-1 Hit Rate (%)")
    ax1.set_xlim(0, 122)
    ax2.set_xlabel("Mean Regret")
    max_r = float(df[df["condition"].isin(conds)].groupby(["task_key", "condition"])["regret"].mean().max())
    ax2.set_xlim(0, max(max_r * 1.25, 0.05))
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(format_regret))
    sns.despine(ax=ax1)
    sns.despine(ax=ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=len(handles))
    _set_title(fig, "Per-Task Top-1 Accuracy & Mean Regret", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig04_per_task_accuracy_bar", dpi=dpi, formats=formats)


def plot_fig05_latency_comparison_bar(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    cas = stable_df[stable_df["condition"] == "cascade"] if "condition" in stable_df.columns else stable_df
    groups: List[Tuple[str, pd.Series]] = []
    for tier_key, label in (("index", "Tier 0"), ("laya", "Tier 1"), ("llm", "Tier 2")):
        s = cas[cas["tier"] == tier_key]["latency_seconds"]
        if len(s) > 0:
            groups.append((label, s))
    for pk, label in (("cold", "Cascade (Cold)"), ("warm", "Cascade (Warm)")):
        s = cas[cas["pass_kind"] == pk]["latency_seconds"]
        if len(s) > 0:
            groups.append((label, s))
    ag = stable_df[stable_df["condition"] == "agent_full"]["latency_seconds"] if "condition" in stable_df.columns else pd.Series(dtype=float)
    if len(ag) > 0:
        groups.append(("Agent Full", ag))
    if not groups:
        return None

    labels = [g[0] for g in groups]
    p50 = [float(np.percentile(g[1], 50)) for g in groups]
    p95 = [float(np.percentile(g[1], 95)) for g in groups]
    p99 = [float(np.percentile(g[1], 99)) for g in groups]
    all_vals = [v for v in (p50 + p95 + p99) if v > 0]
    use_log = bool(all_vals and (max(all_vals) / max(min(all_vals), 1e-6) >= 100.0))

    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    x = np.arange(len(labels))
    w = 0.26
    for idx_m, (vals, mname, col) in enumerate([(p50, "P50", "#009E73"), (p95, "P95", "#E69F00"), (p99, "P99", "#0072B2")]):
        plot_vals = [max(v, 1e-5) if use_log else v for v in vals]
        cont = ax.bar(x + (idx_m - 1) * w, plot_vals, width=w, color=col, label=mname)
        ax.bar_label(cont, labels=[format_latency(v) for v in vals], padding=3, fontsize=8)

    if use_log:
        ax.set_yscale("log")
        ax.set_ylim(max(min(all_vals) * 0.5, 1e-5), max(all_vals) * 3.0)
    else:
        ax.set_ylim(0, max(all_vals or [0.01]) * 1.25)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_latency))
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Execution Tier / Mode")
    ax.set_ylabel("Decision Latency (log scale)" if use_log else "Decision Latency")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    sns.despine(ax=ax)
    _set_title(fig, "Latency Percentiles (P50 / P95 / P99) by Tier", show_titles)
    return save_figure(fig, out_dir, "fig05_latency_comparison_bar", dpi=dpi, formats=formats)


def plot_fig06_latency_histogram(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    cas = stable_df[stable_df["condition"] == "cascade"] if "condition" in stable_df.columns else stable_df
    series_list = []
    for pk, lbl, col in (("cold", "Cascade (Cold)", "#56B4E9"), ("warm", "Cascade (Warm)", "#009E73")):
        s = cas[cas["pass_kind"] == pk]["latency_seconds"].dropna()
        if len(s) > 1:
            series_list.append((lbl, s, col))
    ag = stable_df[stable_df["condition"] == "agent_full"]["latency_seconds"].dropna() if "condition" in stable_df.columns else pd.Series(dtype=float)
    if len(ag) > 1:
        series_list.append(("Agent Full", ag, "#0072B2"))
    if not series_list:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.6), layout="constrained")
    for lbl, s, col in series_list:
        sns.histplot(s, ax=ax, color=col, label=lbl, stat="density", alpha=0.35, kde=s.nunique() > 1)
        p50, p95 = float(np.percentile(s, 50)), float(np.percentile(s, 95))
        ax.axvline(p50, color=col, linestyle="--", linewidth=1.3)
        ax.axvline(p95, color=col, linestyle=":", linewidth=1.3)

    ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_latency))
    ax.set_xlabel("End-to-End Decision Latency")
    ax.set_ylabel("Density")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=len(series_list))
    sns.despine(ax=ax)
    _set_title(fig, "Decision Latency Distribution (Dashed=P50, Dotted=P95)", show_titles)
    return save_figure(fig, out_dir, "fig06_latency_histogram", dpi=dpi, formats=formats)


def plot_fig07_confidence_histogram(
    stable_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    if "tier1_confidence" not in stable_df.columns:
        return None
    sub = stable_df[stable_df["tier1_confidence"].notna()].copy()
    if len(sub) == 0:
        return None
    sub["conf"] = pd.to_numeric(sub["tier1_confidence"], errors="coerce")
    sub = sub[sub["conf"].notna()]
    if len(sub) == 0:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.5), layout="constrained")
    correct = sub[sub["regret"] <= 0.05]["conf"]
    incorrect = sub[sub["regret"] > 0.05]["conf"]
    if len(correct) > 0:
        sns.histplot(correct, ax=ax1, color="#009E73", label="Correct (regret <= 0.05)", bins=12, alpha=0.55)
    if len(incorrect) > 0:
        sns.histplot(incorrect, ax=ax1, color="#D55E00", label="Incorrect (regret > 0.05)", bins=12, alpha=0.55)
    ax1.set_xlabel("Tier 1 Confidence")
    ax1.set_ylabel("Count")
    ax1.set_xlim(0, 1.02)
    ax1.legend(loc="upper left")
    sns.despine(ax=ax1)

    ece, bins_df = expected_calibration_error(sub["conf"].tolist(), sub["regret"].tolist())
    ax2.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Perfect Calibration")
    if len(bins_df) > 0:
        ax2.plot(bins_df["mean_conf"], bins_df["empirical_acc"], marker="o", color="#0072B2", linewidth=2.0, label=f"Tier 1 (ECE={ece:.3f})")
    ax2.set_xlabel("Predicted Confidence")
    ax2.set_ylabel("Empirical Accuracy")
    ax2.set_xlim(0, 1.02)
    ax2.set_ylim(0, 1.05)
    ax2.legend(loc="upper left")
    sns.despine(ax=ax2)

    _set_title(fig, "Tier 1 Confidence Separation & Calibration Reliability", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig07_confidence_histogram", dpi=dpi, formats=formats)


def plot_fig08_cost_quality_curve(
    cq_df: pd.DataFrame,
    out_dir: Path,
    pricing: Optional[PricingConfig] = None,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    if len(cq_df) == 0:
        return None
    p_cfg = pricing or PricingConfig()
    llm_cost_per_call = (1000.0 / 1e6) * p_cfg.default_input_per_1m_usd + (150.0 / 1e6) * p_cfg.default_output_per_1m_usd
    esc = cq_df["escalation_rate"].to_numpy(dtype=float)
    cost_1k = esc * llm_cost_per_call * 1000.0 + p_cfg.tier1_per_1k_calls_usd

    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    st_c = _style_for("cascade")
    st_r = _style_for("random_router")
    ax.plot(cost_1k, cq_df["cascade_mean_regret"], marker=st_c["marker"], color=st_c["color"], linewidth=2.2, label="Cascade Confidence Gate")
    ax.plot(cost_1k, cq_df["random_router_mean_regret"], marker=st_r["marker"], color=st_r["color"], linestyle=st_r["ls"], linewidth=1.8, label=st_r["label"])
    if "random_router_std" in cq_df.columns:
        mu = cq_df["random_router_mean_regret"].to_numpy(dtype=float)
        sd = cq_df["random_router_std"].to_numpy(dtype=float)
        ax.fill_between(cost_1k, np.maximum(0.0, mu - 1.96 * sd), mu + 1.96 * sd, color=st_r["color"], alpha=0.15)
    ref_reg = float(cq_df["cascade_mean_regret"].iloc[-1])
    ax.axhline(ref_reg, color=_style_for("agent_full")["color"], linestyle=":", linewidth=1.6, label="Agent Full Reference")

    ax.set_xlabel("Estimated Cost per 1K Requests (USD)")
    ax.set_ylabel("Mean Decision Regret")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_regret))
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ticks = ax.get_xticks()
    denom = max(llm_cost_per_call * 1000.0, 1e-6)
    ax_top.set_xticks(ticks)
    ax_top.set_xticklabels([f"{max(0.0, min(100.0, (t - p_cfg.tier1_per_1k_calls_usd) / denom * 100.0)):.0f}%" for t in ticks])
    ax_top.set_xlabel("LLM Escalation Rate (%)")
    ax.legend(loc="upper right")
    sns.despine(ax=ax, top=False)
    _set_title(fig, "Cost-Quality Pareto Frontier", show_titles)
    return save_figure(fig, out_dir, "fig08_cost_quality_curve", dpi=dpi, formats=formats)


def plot_fig09_drift_time_series(
    drift_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    if "round_regrets_json" not in drift_df.columns or len(drift_df) == 0:
        return None
    profs = [p for p in ("sudden", "gradual", "sudden_then_recover", "wsdream2") if p in set(drift_df["profile"])]
    if not profs:
        return None

    n_p = len(profs)
    ncols = 2 if n_p > 1 else 1
    nrows = (n_p + 1) // 2 if n_p > 1 else 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.4 * ncols, 4.0 * nrows), layout="constrained")
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, prof in enumerate(profs):
        ax = axes_flat[idx]
        sub_p = drift_df[drift_df["profile"] == prof]
        onset = int(sub_p["degrade_start_round"].iloc[0]) if "degrade_start_round" in sub_p.columns else 8
        for cond in dict.fromkeys(sub_p["condition"].tolist()):
            c_sub = sub_p[sub_p["condition"] == cond]
            traces = [np.cumsum(json.loads(x)) for x in c_sub["round_regrets_json"].dropna()]
            if not traces:
                continue
            min_len = min(len(t) for t in traces)
            mat = np.vstack([t[:min_len] for t in traces])
            mean_curve = np.mean(mat, axis=0)
            st = _style_for(cond)
            ax.plot(np.arange(min_len), mean_curve, color=st["color"], linestyle=st["ls"], linewidth=2.0, label=st["label"])
        ax.axvline(onset, color="#dc2626", linestyle="--", linewidth=1.2, label="Drift Onset" if idx == 0 else None)
        ax.set_xlabel("Drift Round (t)")
        ax.set_ylabel("Cumulative Drift Regret")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_regret))
        ax.set_title(prof.replace("_", " ").title(), fontsize=11, fontweight="bold")
        sns.despine(ax=ax)

    for j in range(len(profs), len(axes_flat)):
        axes_flat[j].set_visible(False)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=min(4, len(handles)))
    _set_title(fig, "Cumulative Drift Regret Over Time Across Profiles", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig09_drift_time_series", dpi=dpi, formats=formats)


def plot_fig10_online_warmup_stream(
    stream_df: pd.DataFrame,
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    if len(stream_df) == 0:
        return None
    fig, ax1 = plt.subplots(figsize=(8.0, 4.5), layout="constrained")
    x = stream_df["request_idx"].to_numpy()
    ax1.stackplot(
        x,
        stream_df["rolling_t0_pct"],
        stream_df["rolling_t1_pct"],
        stream_df["rolling_t2_pct"],
        labels=[TIER_LABELS["index"], TIER_LABELS["laya"], TIER_LABELS["llm"]],
        colors=[TIER_COLORS["index"], TIER_COLORS["laya"], TIER_COLORS["llm"]],
        alpha=0.75,
    )
    ax1.set_xlabel("Request Index (t)")
    ax1.set_ylabel("Rolling Tier Share (%)")
    ax1.set_ylim(0, 100)

    ax2 = ax1.twinx()
    ax2.plot(x, stream_df["cumulative_cost_savings_pct"], color="#0f172a", linewidth=2.2, linestyle="-", label="Cumulative Cost Savings (%)")
    ax2.set_ylabel("Cumulative Cost Savings (%)")
    ax2.set_ylim(0, 105)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4)
    sns.despine(ax=ax1, right=False)
    _set_title(fig, "Online Warm-Up Stream: Rolling Tier Split & Cost Savings", show_titles)
    return save_figure(fig, out_dir, "fig10_online_warmup_stream", dpi=dpi, formats=formats)


def plot_fig11_heatmaps(
    stable_df: Optional[pd.DataFrame],
    threshold_grid_df: Optional[pd.DataFrame],
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> List[Path]:
    out: List[Path] = []
    if stable_df is not None and len(stable_df) > 0:
        piv_a = stable_df.pivot_table(index="task_key", columns="condition", values="regret", aggfunc="mean")
        if not piv_a.empty:
            fig, ax = plt.subplots(figsize=(max(6.5, 1.2 * len(piv_a.columns)), max(4.5, 0.45 * len(piv_a.index))), layout="constrained")
            sns.heatmap(piv_a, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "Mean Regret"})
            ax.set_xlabel("Method")
            ax.set_ylabel("Task")
            _set_title(fig, "Task x Method Mean Regret", show_titles)
            out.append(save_figure(fig, out_dir, "fig11a_task_method_heatmap", dpi=dpi, formats=formats))

        if "weight_mae_json" in stable_df.columns:
            cas = stable_df[stable_df["condition"] == "cascade"] if "cascade" in set(stable_df["condition"]) else stable_df
            rows_b = []
            for tk, grp in cas.groupby("task_key"):
                dicts = [json.loads(x) if isinstance(x, str) else x for x in grp["weight_mae_json"].dropna()]
                if dicts:
                    rows_b.append({"task_key": tk, **{SHORT_ATTR.get(a, a): float(np.mean([d.get(a, 0.0) for d in dicts])) for a in QWS_ATTRIBUTE_COLUMNS}})
            if rows_b:
                piv_b = pd.DataFrame(rows_b).set_index("task_key")
                fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.45 * len(piv_b))), layout="constrained")
                sns.heatmap(piv_b, annot=True, fmt=".3f", cmap="Blues", ax=ax, cbar_kws={"label": "Weight MAE"})
                ax.set_xlabel("QoS Attribute")
                ax.set_ylabel("Task")
                _set_title(fig, "Per-Task x QoS Attribute Weight MAE (Cascade)", show_titles)
                out.append(save_figure(fig, out_dir, "fig11b_qos_weight_error_heatmap", dpi=dpi, formats=formats))

    if threshold_grid_df is not None and len(threshold_grid_df) > 0:
        piv_r = threshold_grid_df.pivot(index="similarity_threshold", columns="confidence_threshold", values="mean_regret")
        piv_c = threshold_grid_df.pivot(index="similarity_threshold", columns="confidence_threshold", values="cost_per_1k_usd")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), layout="constrained")
        sns.heatmap(piv_r, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax1, cbar_kws={"label": "Mean Regret"})
        ax1.set_xlabel("Confidence Threshold")
        ax1.set_ylabel("Similarity Threshold")
        sns.heatmap(piv_c, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax2, cbar_kws={"label": "Cost / 1K Reqs ($)"})
        ax2.set_xlabel("Confidence Threshold")
        ax2.set_ylabel("Similarity Threshold")
        _set_title(fig, "Threshold Sensitivity: Regret & Cost per 1K Requests", show_titles, is_fig=True)
        out.append(save_figure(fig, out_dir, "fig11c_threshold_sensitivity_heatmap", dpi=dpi, formats=formats))
    return out


def plot_fig12_scalability_robustness(
    scalability_df: Optional[pd.DataFrame],
    missingness_df: Optional[pd.DataFrame],
    stability_df: Optional[pd.DataFrame],
    out_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
) -> Optional[Path]:
    panels = [df is not None and len(df) > 0 for df in (scalability_df, missingness_df, stability_df)]
    if not any(panels):
        return None
    n_p = sum(panels)
    fig, axes = plt.subplots(1, n_p, figsize=(4.8 * n_p, 4.4), layout="constrained")
    if n_p == 1:
        axes = [axes]
    ax_idx = 0

    if scalability_df is not None and len(scalability_df) > 0:
        ax = axes[ax_idx]
        ax_idx += 1
        agg = scalability_df.groupby(["pool_size", "condition"], as_index=False)["latency_seconds"].mean()
        for cond in dict.fromkeys(agg["condition"].tolist()):
            sub = agg[agg["condition"] == cond].sort_values("pool_size")
            st = _style_for(cond)
            ax.plot(sub["pool_size"], sub["latency_seconds"], marker=st["marker"], color=st["color"], linestyle=st["ls"], linewidth=2.0, label=st["label"])
        ax.set_xlabel("Candidate Pool Size (services)")
        ax.set_ylabel("Mean Latency")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_latency))
        ax.legend(loc="upper left")
        sns.despine(ax=ax)

    if missingness_df is not None and len(missingness_df) > 0:
        ax = axes[ax_idx]
        ax_idx += 1
        agg = missingness_df.groupby(["missing_fraction", "condition"], as_index=False)["regret"].mean()
        for cond in dict.fromkeys(agg["condition"].tolist()):
            sub = agg[agg["condition"] == cond].sort_values("missing_fraction")
            st = _style_for(cond)
            ax.plot(sub["missing_fraction"] * 100.0, sub["regret"], marker=st["marker"], color=st["color"], linestyle=st["ls"], linewidth=2.0, label=st["label"])
        ax.set_xlabel("Missing QoS (%)")
        ax.set_ylabel("Mean Regret")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_regret))
        ax.legend(loc="upper left")
        sns.despine(ax=ax)

    if stability_df is not None and len(stability_df) > 0:
        ax = axes[ax_idx]
        x_col = "temperature" if "temperature" in stability_df.columns else None
        if x_col is not None:
            sns.boxplot(data=stability_df, x=x_col, y="agreement_rate", ax=ax, color="#56B4E9")
            ax.set_xlabel("Sampling Temperature")
        else:
            sns.boxplot(data=stability_df, y="agreement_rate", ax=ax, color="#56B4E9")
            ax.set_xlabel("Repeated Prompts")
        ax.set_ylabel("Agreement Rate")
        ax.set_ylim(0, 1.08)
        sns.despine(ax=ax)

    _set_title(fig, "Scalability, Missingness Robustness & Prompt Stability", show_titles, is_fig=True)
    return save_figure(fig, out_dir, "fig12_scalability_robustness", dpi=dpi, formats=formats)


def build_all_figures(
    runs_dir: Path,
    tables_dir: Path,
    figures_dir: Path,
    show_titles: bool = True,
    dpi: int = 300,
    formats: Sequence[str] = ("png",),
    pricing: Optional[PricingConfig] = None,
) -> List[Path]:
    apply_publication_style()
    generated: List[Path] = []

    stable_files = sorted(runs_dir.glob("*stable*.csv"))
    st_df = pd.concat([pd.read_csv(f) for f in stable_files], ignore_index=True) if stable_files else None
    if st_df is not None and len(st_df) > 0:
        for fn in (
            plot_fig01_qos_radar,
            plot_fig02_tier_traffic_donut,
            plot_fig03_method_comparison_bar,
            plot_fig04_per_task_accuracy_bar,
            plot_fig05_latency_comparison_bar,
            plot_fig06_latency_histogram,
            plot_fig07_confidence_histogram,
        ):
            p = fn(st_df, figures_dir, show_titles=show_titles, dpi=dpi, formats=formats)
            if p is not None:
                generated.append(p)

    cq_candidates = [tables_dir / "cost_quality_curve.csv", runs_dir / "cost_quality_curve.csv"]
    cq_path = next((p for p in cq_candidates if p.exists()), None)
    if cq_path is not None:
        p = plot_fig08_cost_quality_curve(pd.read_csv(cq_path), figures_dir, pricing=pricing, show_titles=show_titles, dpi=dpi, formats=formats)
        if p is not None:
            generated.append(p)

    drift_files = sorted(runs_dir.glob("*drift*.csv"))
    if drift_files:
        dr_df = pd.concat([pd.read_csv(f) for f in drift_files], ignore_index=True)
        p = plot_fig09_drift_time_series(dr_df, figures_dir, show_titles=show_titles, dpi=dpi, formats=formats)
        if p is not None:
            generated.append(p)

    onl_path = runs_dir / "online_stream.csv"
    if onl_path.exists():
        p = plot_fig10_online_warmup_stream(pd.read_csv(onl_path), figures_dir, show_titles=show_titles, dpi=dpi, formats=formats)
        if p is not None:
            generated.append(p)

    tg_path = runs_dir / "threshold_grid.csv"
    tg_df = pd.read_csv(tg_path) if tg_path.exists() else None
    generated.extend(plot_fig11_heatmaps(st_df, tg_df, figures_dir, show_titles=show_titles, dpi=dpi, formats=formats))

    sc_path = runs_dir / "scalability.csv"
    mi_path = runs_dir / "missingness.csv"
    sb_candidates = [runs_dir / "stability_multi_temp.csv", tables_dir / "stability_check.csv"]
    sb_path = next((p for p in sb_candidates if p.exists()), None)
    p12 = plot_fig12_scalability_robustness(
        pd.read_csv(sc_path) if sc_path.exists() else None,
        pd.read_csv(mi_path) if mi_path.exists() else None,
        pd.read_csv(sb_path) if sb_path is not None else None,
        figures_dir,
        show_titles=show_titles,
        dpi=dpi,
        formats=formats,
    )
    if p12 is not None:
        generated.append(p12)

    return generated
