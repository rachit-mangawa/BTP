from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from scripts.eval.metrics import bootstrap_ci

INK = "#0f172a"
GRID = "#e2e8f0"
CANVAS = "#ffffff"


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

PALETTE: Dict[str, str] = {
    "ours_teal": "#0B7A83",
    "ours_navy": "#1E3A6D",
    "forest": "#1B6B3A",
    "crimson": "#B22222",
    "cobalt": "#1F4EA3",
    "slate": "#2C4866",
    "rust": "#A84A0C",
    "black": "#111111",
    "grey": "#666666",
}

OKABE_ITO: Dict[str, str] = {
    "global_fixed": PALETTE["rust"],
    "lookup_table": PALETTE["slate"],
    "local_embed_nearest": PALETTE["forest"],
    "local_embed_softmax": PALETTE["cobalt"],
    "decision_only": PALETTE["ours_teal"],
    "easy": PALETTE["forest"],
    "medium": PALETTE["rust"],
    "hard": PALETTE["crimson"],
}

METHOD_LABELS: Dict[str, str] = {
    "global_fixed": "Global Fixed",
    "lookup_table": "Lookup Table",
    "local_embed_nearest": "Local Embed (Nearest)",
    "local_embed_softmax": "Local Embed (Softmax)",
    "decision_only": "Tier 1 Decision Only",
}

PAPER_PALETTE: Dict[str, str] = {
    "cascade_full_t0_t1_t2": PALETTE["ours_navy"],
    "cascade_cost_matched_tau": PALETTE["forest"],
    "agent_full_t2": PALETTE["crimson"],
    "direct_weight_ood_ablation": PALETTE["slate"],
    "supervised_ridge_t1": PALETTE["cobalt"],
    "non_decoupled_llm_cascade": PALETTE["rust"],
    "margin_router_t0_t2": PALETTE["rust"],
    "exact_hash_t0_t1_t2": PALETTE["ours_teal"],
    "cascade_local_t1_t2": PALETTE["cobalt"],
    "decision_only": PALETTE["ours_teal"],
    "naive_service_id_cache": PALETTE["grey"],
    "global_fixed": PALETTE["black"],
    "lookup_table": PALETTE["forest"],
    "cascade": PALETTE["ours_navy"],
}

PAPER_MARKERS: Dict[str, str] = {
    "cascade_full_t0_t1_t2": "*",
    "cascade_cost_matched_tau": "p",
    "agent_full_t2": "s",
    "direct_weight_ood_ablation": "v",
    "supervised_ridge_t1": "P",
    "non_decoupled_llm_cascade": "X",
    "margin_router_t0_t2": "^",
    "exact_hash_t0_t1_t2": "D",
    "cascade_local_t1_t2": "o",
    "decision_only": "P",
    "naive_service_id_cache": "v",
    "global_fixed": "X",
    "lookup_table": "D",
    "cascade": "*",
}

PAPER_LABELS: Dict[str, str] = {
    "cascade_full_t0_t1_t2": "Cascade (T0+T1+T2)",
    "cascade_cost_matched_tau": "Cascade Cost-Matched",
    "agent_full_t2": "Agent Full (T2)",
    "direct_weight_ood_ablation": "Direct Weight (No Archetypes)",
    "supervised_ridge_t1": "Supervised Ridge (T1)",
    "non_decoupled_llm_cascade": "Non-Decoupled LLM Cascade",
    "margin_router_t0_t2": "Margin Router (T0->T2)",
    "exact_hash_t0_t1_t2": "Exact Hash (T0+T1+T2)",
    "cascade_local_t1_t2": "Cascade Local (T1+T2)",
    "decision_only": "Tier 1 Decision Only",
    "naive_service_id_cache": "Naive ID Cache",
    "global_fixed": "Global Fixed",
    "lookup_table": "Lookup Table",
    "cascade": "Cascade (T0+T1+T2)",
}

CORE4_ORDER: List[str] = ["naive", "full_decision", "mixed", "mixed_llm_reasoner"]
CORE4_LABELS: Dict[str, str] = {
    "naive": "Naive",
    "full_decision": "Full Decision",
    "mixed": "Mixed",
    "mixed_llm_reasoner": "Mixed + LLM (Ours)",
}
CORE4_COLORS: Dict[str, str] = {
    "naive": PALETTE["grey"],
    "full_decision": PALETTE["rust"],
    "mixed": PALETTE["ours_teal"],
    "mixed_llm_reasoner": PALETTE["ours_navy"],
}
CORE4_MARKERS: Dict[str, str] = {
    "naive": "o",
    "full_decision": "s",
    "mixed": "^",
    "mixed_llm_reasoner": "*",
}


_DEFAULT_FORMATS: List[str] = ["png"]


def set_default_formats(formats: List[str] | tuple[str, ...]) -> None:
    global _DEFAULT_FORMATS
    cleaned = [str(f).strip().lstrip(".") for f in formats if str(f).strip()]
    if cleaned:
        _DEFAULT_FORMATS = cleaned


def _save_fig(
    fig: plt.Figure,
    stem: Path,
    dpi: int = 300,
    formats: List[str] | tuple[str, ...] | None = None,
) -> List[Path]:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for ext in (formats or _DEFAULT_FORMATS):
        p = stem.with_suffix(f".{ext.lstrip('.')}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor=CANVAS)
        paths.append(p)
    plt.close(fig)
    return paths


def _apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "lines.linewidth": 1.6,
            "lines.markersize": 5.5,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, color="#D9D9D9", linestyle="--", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def _panel_tag(ax: plt.Axes, tag: str) -> None:
    ax.text(
        -0.08,
        1.05,
        tag,
        transform=ax.transAxes,
        fontsize=9.0,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=INK,
    )


def plot_s1_difficulty_degradation(
    s1_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    tiers = ["easy", "medium", "hard"]
    methods = ["global_fixed", "lookup_table", "local_embed_nearest", "local_embed_softmax"]
    x = np.arange(len(tiers), dtype=float)
    width = 0.19

    for idx, m in enumerate(methods):
        means, lo_errs, hi_errs = [], [], []
        for t in tiers:
            vals = s1_df.loc[(s1_df["tier"] == t) & (s1_df["method"] == m), "regret"].tolist()
            ci = bootstrap_ci(vals, n_resamples=1000, seed=42)
            means.append(ci.mean)
            lo_errs.append(max(0.0, ci.mean - ci.lower))
            hi_errs.append(max(0.0, ci.upper - ci.mean))
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x + offset,
            means,
            width,
            yerr=[lo_errs, hi_errs],
            capsize=2.5,
            label=METHOD_LABELS[m],
            color=OKABE_ITO[m],
            edgecolor=INK,
            linewidth=0.5,
        )
        ax1.bar_label(bars, fmt="%.3f", fontsize=7, padding=2, rotation=90)

    ax1.set_xticks(x, [t.capitalize() for t in tiers])
    ax1.set_ylabel("Mean Regret (95% CI)")
    ax1.set_title("A. Zero-Cost Baseline Regret by Difficulty")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax1.set_ylim(0, max(0.045, float(s1_df["regret"].mean()) * 2.5))
    ax1.legend(loc="upper left", fontsize=8)

    sub_near = s1_df[s1_df["method"] == "local_embed_nearest"]
    for t in tiers:
        vals = np.sort(sub_near.loc[sub_near["tier"] == t, "regret"].to_numpy(dtype=float))
        y = np.arange(1, len(vals) + 1, dtype=float) / max(1, len(vals))
        ax2.step(vals, y, where="post", label=f"{t.capitalize()} (mean={vals.mean():.4f})", color=OKABE_ITO[t], linewidth=2.0)

    ax2.set_xlabel("Per-Query Regret (Local Embed Nearest)")
    ax2.set_ylabel("Empirical CDF")
    ax2.set_title("B. Regret Tail Spike on Hard Compound Tasks")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax2.legend(loc="lower right", fontsize=8.5)

    return _save_fig(fig, out_dir / "fig_s1_difficulty_degradation", dpi=dpi)


def plot_s1_task_method_heatmap(
    s1_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    methods = ["global_fixed", "lookup_table", "local_embed_nearest", "local_embed_softmax"]
    task_order = (
        s1_df[["task_key", "tier"]]
        .drop_duplicates()
        .assign(tier_ord=lambda d: d["tier"].map({"easy": 0, "medium": 1, "hard": 2}))
        .sort_values(["tier_ord", "task_key"])
    )
    tasks = task_order["task_key"].tolist()
    tier_map = dict(zip(task_order["task_key"], task_order["tier"]))

    piv = (
        s1_df.groupby(["task_key", "method"])["regret"]
        .mean()
        .unstack("method")
        .reindex(index=tasks, columns=methods)
    )
    margins = (
        s1_df[s1_df["method"] == "local_embed_nearest"]
        .groupby("task_key")["margin"]
        .mean()
        .reindex(tasks)
    )

    fig, (ax_hm, ax_bar) = plt.subplots(
        1, 2, figsize=(11.0, 7.6), gridspec_kw={"width_ratios": [3.0, 1.3]}, sharey=True, layout="constrained"
    )
    im = ax_hm.imshow(piv.to_numpy(dtype=float), aspect="auto", cmap="YlOrRd")
    ax_hm.set_xticks(np.arange(len(methods)), [METHOD_LABELS[m] for m in methods], rotation=20, ha="right")
    y_labels = [f"[{tier_map[t][0].upper()}] {t}" for t in tasks]
    ax_hm.set_yticks(np.arange(len(tasks)), y_labels, fontsize=8)
    for i in range(len(tasks)):
        for j in range(len(methods)):
            val = float(piv.iloc[i, j])
            txt_color = "#ffffff" if val > float(piv.to_numpy().max()) * 0.55 else INK
            ax_hm.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7.5, color=txt_color)
    ax_hm.axhline(7.5, color=INK, linewidth=1.2, linestyle="--")
    ax_hm.axhline(15.5, color=INK, linewidth=1.2, linestyle="--")
    ax_hm.set_title("A. Mean Regret by Task & Local Method")
    fig.colorbar(im, ax=ax_hm, fraction=0.035, pad=0.02, label="Mean Regret")

    bar_colors = [OKABE_ITO[tier_map[t]] for t in tasks]
    bars = ax_bar.barh(np.arange(len(tasks)), margins.to_numpy(dtype=float), color=bar_colors, edgecolor=INK, linewidth=0.4)
    ax_bar.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax_bar.axhline(7.5, color=INK, linewidth=1.2, linestyle="--")
    ax_bar.axhline(15.5, color=INK, linewidth=1.2, linestyle="--")
    ax_bar.set_xlabel("Embedding Margin ($s_{(1)} - s_{(2)}$)")
    ax_bar.set_title("B. Margin Collapse on Hard Tasks")
    ax_bar.set_xlim(0, float(margins.max()) * 1.25)

    return _save_fig(fig, out_dir / "fig_s1_task_method_heatmap", dpi=dpi)


def plot_s2_decision_vs_local(
    s1_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    tiers = ["easy", "medium", "hard"]
    x = np.arange(len(tiers), dtype=float)
    width = 0.24

    comp = [
        ("local_embed_nearest", s1_df[s1_df["method"] == "local_embed_nearest"].rename(columns={"tier": "difficulty"})),
        ("local_embed_softmax", s1_df[s1_df["method"] == "local_embed_softmax"].rename(columns={"tier": "difficulty"})),
        ("decision_only", s2_df),
    ]
    for idx, (m_key, df_m) in enumerate(comp):
        means = [float(df_m.loc[df_m["difficulty"] == t, "regret"].mean()) for t in tiers]
        hits = [float(df_m.loc[df_m["difficulty"] == t, "top1_hit"].mean()) for t in tiers]
        bars = ax1.bar(
            x + (idx - 1.0) * width,
            means,
            width,
            label=METHOD_LABELS[m_key],
            color=OKABE_ITO[m_key],
            edgecolor=INK,
            linewidth=0.5,
        )
        for b, h in zip(bars, hits):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.0006,
                f"{b.get_height():.3f}\n({h*100:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax1.set_xticks(x, [t.capitalize() for t in tiers])
    ax1.set_ylabel("Mean Regret (Top-1 Hit %)")
    ax1.set_title("A. Decision Model vs. Local Baselines")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax1.set_ylim(0, max(0.028, float(s1_df["regret"].mean()) * 1.6))
    ax1.legend(loc="upper left", fontsize=8)

    bins = [(0.0, 0.5, "<0.50"), (0.5, 0.7, "0.50-0.70"), (0.7, 1.01, ">=0.70")]
    b_labels, b_mae, b_hard_share = [], [], []
    for lo, hi, lbl in bins:
        sub = s2_df[(s2_df["confidence"] >= lo) & (s2_df["confidence"] < hi)]
        b_labels.append(f"{lbl}\n(n={len(sub)})")
        b_mae.append(float(sub["w_mae"].mean()) if len(sub) else 0.0)
        b_hard_share.append(float((sub["difficulty"] == "hard").mean() * 100.0) if len(sub) else 0.0)

    bx = np.arange(len(bins), dtype=float)
    bars_mae = ax2.bar(bx - 0.18, b_mae, 0.35, label="Mean Weight MAE", color="#0072B2", edgecolor=INK, linewidth=0.5)
    ax2.bar_label(bars_mae, fmt="%.3f", fontsize=8, padding=2)
    ax2.set_xticks(bx, b_labels)
    ax2.set_ylabel("Mean Weight MAE", color="#0072B2")
    ax2.set_ylim(0, max(b_mae) * 1.28 if max(b_mae) > 0 else 0.1)

    ax2_r = ax2.twinx()
    bars_h = ax2_r.bar(bx + 0.18, b_hard_share, 0.35, label="Hard-Task Share (%)", color="#D55E00", edgecolor=INK, linewidth=0.5, alpha=0.85)
    ax2_r.bar_label(bars_h, fmt="%.0f%%", fontsize=8, padding=2)
    ax2_r.set_ylabel("Hard-Task Share (%)", color="#D55E00")
    ax2_r.set_ylim(0, 118)
    ax2_r.grid(False)
    ax2.set_title("B. Tier 1 Confidence vs. Weight Error & Hard Share")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)

    return _save_fig(fig, out_dir / "fig_s2_decision_vs_local", dpi=dpi)


def plot_s3_indexer_plus_decision(
    s3_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")

    passes = ["cold", "warm"]
    p50 = [float(s3_df.loc[s3_df["pass_kind"] == p, "latency_ms"].median()) for p in passes]
    p95 = [float(s3_df.loc[s3_df["pass_kind"] == p, "latency_ms"].quantile(0.95)) for p in passes]
    t1_red = [float(s3_df.loc[s3_df["pass_kind"] == p, "t0_hit"].mean() * 100.0) for p in passes]

    px = np.arange(len(passes), dtype=float)
    b1 = ax1.bar(px - 0.18, p50, 0.34, label="Latency P50 (ms)", color="#009E73", edgecolor=INK, linewidth=0.5)
    b2 = ax1.bar(px + 0.18, p95, 0.34, label="Latency P95 (ms)", color="#56B4E9", edgecolor=INK, linewidth=0.5)
    ax1.bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    ax1.bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    ax1.set_xticks(px, [f"Cold\n(T1 Red: {t1_red[0]:.1f}%)", f"Warm\n(T1 Red: {t1_red[1]:.1f}%)"])
    ax1.set_ylabel("End-to-End Latency (ms)")
    ax1.set_title("A. Cold vs. Warm Latency & API Call Reduction")
    ax1.set_ylim(0, max(p95) * 1.25 if max(p95) > 0 else 100.0)
    ax1.legend(loc="upper right", fontsize=8.5)

    warm = s3_df[s3_df["pass_kind"] == "warm"]
    tiers = ["easy", "medium", "hard"]
    wx = np.arange(len(tiers), dtype=float)
    reg_means = [float(warm.loc[warm["difficulty"] == t, "regret"].mean()) for t in tiers]
    poison_rates = []
    for t in tiers:
        hits = warm[(warm["difficulty"] == t) & (warm["tier_used"] == "index")]
        poison_rates.append(float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0)

    b_reg = ax2.bar(wx - 0.18, reg_means, 0.34, label="Warm Mean Regret", color="#0072B2", edgecolor=INK, linewidth=0.5)
    ax2.bar_label(b_reg, fmt="%.4f", fontsize=8, padding=2)
    ax2.set_xticks(wx, [t.capitalize() for t in tiers])
    ax2.set_ylabel("Mean Regret", color="#0072B2")
    ax2.set_ylim(0, max(reg_means) * 1.35 if max(reg_means) > 0 else 0.01)

    ax2_r = ax2.twinx()
    b_poi = ax2_r.bar(wx + 0.18, poison_rates, 0.34, label="Write-Back Poison Rate (%)", color="#D55E00", edgecolor=INK, linewidth=0.5, alpha=0.85)
    ax2_r.bar_label(b_poi, fmt="%.1f%%", fontsize=8, padding=2)
    ax2_r.set_ylabel("Write-Back Poison Rate (%)", color="#D55E00")
    ax2_r.set_ylim(0, max(15.0, max(poison_rates) * 1.3))
    ax2_r.grid(False)
    ax2.set_title("B. Warm Regret & Un-Gated Write-Back Poisoning")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    return _save_fig(fig, out_dir / "fig_s3_indexer_plus_decision", dpi=dpi)


def plot_s4_calibration_pareto(
    cal_df: pd.DataFrame,
    locked: Dict[str, float],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    tau_t0_star = float(locked["tau_t0_star"])
    tau_t1_star = float(locked["tau_t1_star"])

    for policy, style in (("ungated", "--"), ("gated", "-")):
        sub = cal_df[(cal_df["write_back_policy"] == policy) & (cal_df["tau_t0"] == tau_t0_star)].sort_values("tau_t1")
        color = "#D55E00" if policy == "ungated" else "#0072B2"
        ax1.plot(
            sub["cost_per_1k_usd"],
            sub["hard_regret"],
            linestyle=style,
            marker="o",
            color=color,
            linewidth=2.0,
            label=f"{policy.capitalize()} (tau_T0={tau_t0_star})",
        )
        ax2.plot(
            sub["tau_t1"],
            sub["hard_w_mae"],
            linestyle=style,
            marker="s",
            color=color,
            linewidth=2.0,
            label=f"Hard Weight MAE ({policy})",
        )

    star_row = cal_df[
        (cal_df["write_back_policy"] == "gated")
        & (cal_df["tau_t0"] == tau_t0_star)
        & (cal_df["tau_t1"] == tau_t1_star)
    ]
    if len(star_row) > 0:
        r0 = star_row.iloc[0]
        ax1.scatter(
            [r0["cost_per_1k_usd"]],
            [r0["hard_regret"]],
            s=140,
            marker="*",
            color="#009E73",
            zorder=5,
            label=f"Locked (tau_T0={tau_t0_star}, tau_T1={tau_t1_star})",
        )
        ax2.axvline(tau_t1_star, color="#009E73", linestyle=":", linewidth=1.6, label=f"Locked tau_T1*={tau_t1_star}")

    ax1.set_xlabel("Total Cost ($ / 1k Queries)")
    ax1.set_ylabel("Hard-Task Mean Regret")
    ax1.set_title("A. Calibration Pareto: Cost vs. Hard Regret")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.4f}"))
    ax1.legend(loc="upper right", fontsize=8)

    ax2.set_xlabel("Tier 1 Confidence Threshold (tau_T1)")
    ax2.set_ylabel("Hard-Task Weight MAE")
    ax2.set_title("B. Hard Weight MAE Across Confidence Gate")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax2.legend(loc="upper right", fontsize=8)

    return _save_fig(fig, out_dir / "fig_s4_calibration_pareto", dpi=dpi)


def plot_s4_full_progression(
    s1_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    s3_df: pd.DataFrame,
    s4_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    test_seeds = set(s4_df["pool_seed"].unique().tolist())
    s1_t = s1_df[(s1_df["method"] == "local_embed_nearest") & (s1_df["pool_seed"].isin(test_seeds))].rename(columns={"tier": "difficulty"})
    s2_t = s2_df[s2_df["pool_seed"].isin(test_seeds)]
    s3_t = s3_df[s3_df["pool_seed"].isin(test_seeds)]
    s4_cas = s4_df[s4_df["method"] == "cascade_full_t0_t1_t2"]
    s4_t2 = s4_df[s4_df["method"] == "agent_full_t2"]

    stages = [
        ("S1: Local Embed", s1_t, False),
        ("S2: Decision Only", s2_t, False),
        ("S3: Index+Decision", s3_t, True),
        ("S4: Full Cascade", s4_cas, True),
        ("Upper: Agent Full T2", s4_t2, True),
    ]
    labels = [s[0] for s in stages]
    hard_top1, hard_mae, warm_lat, cost_1k, poison_pct = [], [], [], [], []
    for _, df_s, has_pass in stages:
        h = df_s[df_s["difficulty"] == "hard"]
        hard_top1.append(float(h["top1_hit"].mean() * 100.0))
        mae_col = "weight_mae" if "weight_mae" in h.columns else "w_mae"
        hard_mae.append(float(h[mae_col].mean()))
        if has_pass and "pass_kind" in df_s.columns:
            w_sub = df_s[df_s["pass_kind"] == "warm"]
            warm_lat.append(float(w_sub["latency_ms"].median()) if len(w_sub) else float(df_s["latency_ms"].median()))
        else:
            warm_lat.append(float(df_s["latency_ms"].median()))
        if "total_cost_usd" in df_s.columns:
            cost_1k.append(float(df_s["total_cost_usd"].mean() * 1000.0))
        elif "t1_cost_usd" in df_s.columns:
            cost_1k.append(float(df_s["t1_cost_usd"].mean() * 1000.0))
        else:
            cost_1k.append(0.0)
        if "write_back_poison" in df_s.columns and "tier_used" in df_s.columns:
            hits = df_s[df_s["tier_used"] == "index"]
            poison_pct.append(float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0)
        else:
            poison_pct.append(0.0)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.6), layout="constrained")
    colors = ["#009E73", "#56B4E9", "#E69F00", "#0072B2", "#334155"]
    x = np.arange(len(labels), dtype=float)

    panels = [
        (axes[0, 0], hard_top1, "Hard Top-1 Hit (%)", "A. Hard-Task Top-1 Accuracy", "%.1f%%"),
        (axes[0, 1], hard_mae, "Hard Weight MAE", "B. Hard-Task Weight MAE", "%.3f"),
        (axes[1, 0], warm_lat, "Warm Latency P50 (ms)", "C. Warm-Pass Latency P50", "%.1f"),
        (axes[1, 1], cost_1k, "Total Cost ($ / 1k)", "D. Cost per 1k Queries & Poison %", "$%.3f"),
    ]
    for ax, vals, ylabel, title, fmt in panels:
        bars = ax.bar(x, vals, width=0.58, color=colors, edgecolor=INK, linewidth=0.6)
        ax.bar_label(bars, fmt=fmt, fontsize=8, padding=2)
        ax.set_xticks(x, labels, rotation=15, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max(vals) * 1.25 if max(vals) > 0 else 1.0)

    for idx, p_val in enumerate(poison_pct):
        if p_val > 0:
            axes[1, 1].text(idx, cost_1k[idx] * 0.45, f"Poison:\n{p_val:.1f}%", ha="center", va="center", fontsize=7.5, color="#ffffff", fontweight="bold")

    return _save_fig(fig, out_dir / "fig_s4_full_progression", dpi=dpi)


def plot_s4_wsdream2_real_drift(
    drift_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.6), layout="constrained")
    cond_style = {
        "cascade": ("3-Tier Cascade (Live MCDM)", "#0072B2", "-"),
        "lookup_table": ("Lookup Table (Live MCDM)", "#009E73", "--"),
        "global_fixed": ("Global Fixed (Live MCDM)", "#E69F00", "-."),
        "naive_service_id_cache": ("Naive service_id Cache", "#D55E00", ":"),
    }
    degrade_start = int(drift_df["degrade_start_round"].iloc[0]) if len(drift_df) else 6
    for cond, (label, color, ls) in cond_style.items():
        sub = drift_df[drift_df["condition"] == cond]
        if len(sub) == 0:
            continue
        mats = [json.loads(s) for s in sub["round_regrets_json"]]
        arr = np.asarray(mats, dtype=float)
        mean_curve = np.mean(arr, axis=0)
        rounds = np.arange(len(mean_curve))
        ax.plot(rounds, mean_curve, label=f"{label} (cum={sub['cumulative_drift_regret'].mean():.3f})", color=color, linestyle=ls, linewidth=2.2)

    ax.axvline(degrade_start, color=INK, linestyle="--", linewidth=1.2, label=f"Drift Onset (round {degrade_start})")
    ax.set_xlabel("Time Slice Round")
    ax.set_ylabel("Mean Per-Round Regret")
    ax.set_title("Real WS-DREAM #2 Temporal Drift (Zero Synthetic Data)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3f}"))
    ax.legend(loc="upper left", fontsize=8.5)
    return _save_fig(fig, out_dir / "fig_s4_wsdream2_real_drift", dpi=dpi)
