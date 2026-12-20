from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import numpy as np
import pandas as pd

from cascade_qos.analysis.figures import CANVAS, GRID, INK, apply_publication_style
from cascade_qos.eval.metrics import bootstrap_ci, build_no_query_untouched_table

OKABE_ITO = {
    "global_fixed": "#D55E00",
    "lookup_table": "#E69F00",
    "local_embed_nearest": "#009E73",
    "local_embed_softmax": "#56B4E9",
    "decision_only": "#0072B2",
    "easy": "#009E73",
    "medium": "#E69F00",
    "hard": "#D55E00",
}

METHOD_LABELS = {
    "global_fixed": "Global Fixed",
    "lookup_table": "Lookup Table",
    "local_embed_nearest": "Local Embed (Nearest)",
    "local_embed_softmax": "Local Embed (Softmax)",
    "decision_only": "Tier 1 Decision Only",
}


def _save_fig(fig: plt.Figure, stem: Path, dpi: int = 300) -> List[Path]:
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    stem.parent.mkdir(parents=True, exist_ok=True)
    p = stem.with_suffix(".png")
    fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.04, facecolor=CANVAS)
    plt.close(fig)
    return [p]


PAPER_PALETTE: Dict[str, str] = {
    "cascade_full_t0_t1_t2": "#004488",
    "cascade_cost_matched_tau": "#117733",
    "agent_full_t2": "#CC3311",
    "direct_weight_ood_ablation": "#AA4499",
    "supervised_ridge_t1": "#6699CC",
    "non_decoupled_llm_cascade": "#882255",
    "margin_router_t0_t2": "#EE7733",
    "exact_hash_t0_t1_t2": "#009988",
    "cascade_local_t1_t2": "#AA3377",
    "decision_only": "#33BBEE",
    "naive_service_id_cache": "#777777",
    "global_fixed": "#BBBBBB",
    "lookup_table": "#009988",
    "cascade": "#004488",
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


def _apply_paper_style() -> None:
    apply_publication_style()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.75,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.4,
            "axes.axisbelow": True,
        }
    )


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_axisbelow(True)


CORE4_ORDER = ["naive", "full_decision", "mixed", "mixed_llm_reasoner"]
CORE4_LABELS: Dict[str, str] = {
    "naive": "Naive",
    "full_decision": "Full Decision",
    "mixed": "Mixed",
    "mixed_llm_reasoner": "Mixed + LLM (Ours)",
}
CORE4_COLORS: Dict[str, str] = {
    "naive": "#777777",
    "full_decision": "#D97724",
    "mixed": "#008877",
    "mixed_llm_reasoner": "#004488",
}
CORE4_MARKERS: Dict[str, str] = {
    "naive": "o",
    "full_decision": "s",
    "mixed": "^",
    "mixed_llm_reasoner": "*",
}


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
    apply_publication_style()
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
    apply_publication_style()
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
    apply_publication_style()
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
    apply_publication_style()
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


def export_stage_tables(
    s1_df: pd.DataFrame,
    s1_gate_df: Optional[pd.DataFrame],
    s2_df: pd.DataFrame,
    s3_df: pd.DataFrame,
    tables_dir: Path,
) -> List[Path]:
    tables_dir.mkdir(parents=True, exist_ok=True)
    out: List[Path] = []

    s1_sum = (
        s1_df.groupby(["tier", "method"], sort=False)
        .agg(
            n=("regret", "count"),
            mean_regret=("regret", "mean"),
            top1_hit_rate=("top1_hit", "mean"),
            ndcg_at_5=("ndcg_at_5", "mean"),
            w_cos_sim=("weight_cosine_sim", "mean"),
            w_mae=("weight_mae", "mean"),
            lat_p50_ms=("latency_ms", "median"),
            mean_max_sim=("max_sim", "mean"),
            mean_margin=("margin", "mean"),
        )
        .reset_index()
    )
    p1 = tables_dir / "stage1_baselines_summary.csv"
    s1_sum.to_csv(p1, index=False)
    out.append(p1)

    if s1_gate_df is not None and len(s1_gate_df) > 0:
        g_sum = (
            s1_gate_df.groupby("strategy", sort=False)
            .agg(
                n=("regret_vs_ws_oracle", "count"),
                regret_vs_ws=("regret_vs_ws_oracle", "mean"),
                top1_agree_ws=("top1_agreement_with_ws", "mean"),
                kendall_tau_top10=("kendall_tau_top10", "mean"),
                lat_p50_ms=("latency_ms", "median"),
            )
            .reset_index()
        )
        pg = tables_dir / "stage1_mcdm_gate_summary.csv"
        g_sum.to_csv(pg, index=False)
        out.append(pg)

    s2_sum = (
        s2_df.groupby("difficulty", sort=False)
        .agg(
            n=("regret", "count"),
            mean_regret=("regret", "mean"),
            top1_hit_rate=("top1_hit", "mean"),
            ndcg_at_5=("ndcg@5", "mean"),
            w_cos_sim=("w_cos_sim", "mean"),
            w_mae=("w_mae", "mean"),
            mean_confidence=("confidence", "mean"),
            lat_p50_ms=("latency_ms", "median"),
            total_t1_cost_usd=("t1_cost_usd", "sum"),
        )
        .reset_index()
    )
    p2 = tables_dir / "stage2_decision_only_summary.csv"
    s2_sum.to_csv(p2, index=False)
    out.append(p2)

    s3_pass_rows = []
    for pk in ("cold", "warm"):
        grp = s3_df[s3_df["pass_kind"] == pk]
        hits = grp[grp["tier_used"] == "index"]
        s3_pass_rows.append(
            {
                "pass_kind": pk,
                "n": len(grp),
                "t0_hit_rate": float(grp["t0_hit"].mean()),
                "t1_call_reduction_pct": float(grp["t0_hit"].mean() * 100.0),
                "lat_p50_ms": float(grp["latency_ms"].median()),
                "lat_p95_ms": float(grp["latency_ms"].quantile(0.95)),
                "total_t1_cost_usd": float(grp["t1_cost_usd"].sum()),
                "mean_regret": float(grp["regret"].mean()),
                "top1_hit_rate": float(grp["top1_hit"].mean()),
                "write_back_poison_rate": float(hits["write_back_poison"].mean()) if len(hits) else 0.0,
            }
        )
    p3 = tables_dir / "stage3_cold_warm_summary.csv"
    pd.DataFrame(s3_pass_rows).to_csv(p3, index=False)
    out.append(p3)
    return out


def plot_s4_calibration_pareto(
    cal_df: pd.DataFrame,
    locked: Dict[str, float],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    apply_publication_style()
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
    apply_publication_style()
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
    apply_publication_style()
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


def build_stage_artifacts(
    runs_dir: Path | str = "results/runs",
    figures_dir: Path | str = "results/figures/stages",
    tables_dir: Path | str = "results/tables/stages",
    dpi: int = 300,
) -> Tuple[List[Path], List[Path]]:
    r_dir = Path(runs_dir)
    f_dir = Path(figures_dir)
    t_dir = Path(tables_dir)

    s1_df = pd.read_csv(r_dir / "stage1_cloud_iaas_baselines.csv")
    gate_p = r_dir / "stage1_mcdm_gate.csv"
    s1_gate_df = pd.read_csv(gate_p) if gate_p.exists() else None
    s2_df = pd.read_csv(r_dir / "stage2_cloud_iaas_decision_only.csv")
    s3_df = pd.read_csv(r_dir / "stage3_cloud_iaas_indexer_decision.csv")

    for name, df in (("stage1", s1_df), ("stage2", s2_df), ("stage3", s3_df)):
        if "is_synthetic_data" in df.columns and bool(df["is_synthetic_data"].any()):
            raise RuntimeError(f"{name} contains synthetic rows")

    figs: List[Path] = []
    figs.extend(plot_s1_difficulty_degradation(s1_df, f_dir, dpi=dpi))
    figs.extend(plot_s1_task_method_heatmap(s1_df, f_dir, dpi=dpi))
    figs.extend(plot_s2_decision_vs_local(s1_df, s2_df, f_dir, dpi=dpi))
    figs.extend(plot_s3_indexer_plus_decision(s3_df, f_dir, dpi=dpi))
    tables = export_stage_tables(s1_df, s1_gate_df, s2_df, s3_df, t_dir)

    cal_p = r_dir / "stage4_calibration_grid.csv"
    lock_p = r_dir / "stage4_locked_params.json"
    s4_p = r_dir / "stage4_cloud_iaas_test.csv"
    drift_p = r_dir / "stage4_wsdream2_real_drift.csv"

    if cal_p.exists() and lock_p.exists():
        cal_df = pd.read_csv(cal_p)
        locked = json.loads(lock_p.read_text(encoding="utf-8"))
        figs.extend(plot_s4_calibration_pareto(cal_df, locked, f_dir, dpi=dpi))
    if s4_p.exists():
        s4_df = pd.read_csv(s4_p)
        if "is_synthetic_data" in s4_df.columns and bool(s4_df["is_synthetic_data"].any()):
            raise RuntimeError("stage4_cloud_iaas_test contains synthetic rows")
        figs.extend(plot_s4_full_progression(s1_df, s2_df, s3_df, s4_df, f_dir, dpi=dpi))
    if drift_p.exists():
        dr_df = pd.read_csv(drift_p)
        if "is_synthetic_data" in dr_df.columns and bool(dr_df["is_synthetic_data"].any()):
            raise RuntimeError("stage4_wsdream2_real_drift contains synthetic rows")
        figs.extend(plot_s4_wsdream2_real_drift(dr_df, f_dir, dpi=dpi))

    return figs, tables


def _prepare_core4_frames(
    s1_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    s3_df: pd.DataFrame,
    s4_df: pd.DataFrame,
    test_seeds: Optional[List[int]] = None,
) -> Dict[str, pd.DataFrame]:
    """Align Stage 1-3 (24 legacy tasks) and Stage 4 (50 held-out families) frames safely.

    Stage 1-3 CSVs evaluate the 24 legacy ``CLOUD_IAAS_TASKS`` whereas Stage 4
    evaluates the 50 held-out ``CLOUD_IAAS_SPLITS['test']`` families. When
    ``pool_seed`` overlaps, Stage 1-3 rows are filtered to ``test_seeds``; if
    there is no overlap (e.g., partial dry runs), all available Stage 1-3 rows
    are retained so downstream figures and tables never receive empty slices.
    Each frame is explicitly tagged via ``benchmark_split``.
    """
    seeds = test_seeds or sorted(int(s) for s in s4_df["pool_seed"].unique())

    def _seed_filter_or_all(df: pd.DataFrame) -> pd.DataFrame:
        if "pool_seed" in df.columns and seeds:
            matched = df[df["pool_seed"].isin(seeds)]
            if len(matched) > 0:
                return matched.copy()
        return df.copy()

    s1_base = s1_df[s1_df["method"] == "local_embed_nearest"] if "method" in s1_df.columns else s1_df
    naive_sub = _seed_filter_or_all(s1_base)
    if "tier" in naive_sub.columns and "difficulty" not in naive_sub.columns:
        naive_sub["difficulty"] = naive_sub["tier"]
    naive_sub["pass_kind"] = "warm"
    naive_sub["tier_used"] = "local_embed"
    naive_sub["total_cost_usd"] = 0.0
    naive_sub["write_back_poison"] = 0
    naive_sub["benchmark_split"] = "legacy_24_tasks"
    naive_sub.attrs["benchmark_split"] = "legacy_24_tasks"

    full_dec_sub = _seed_filter_or_all(s2_df)
    full_dec_sub["pass_kind"] = "warm"
    full_dec_sub["tier_used"] = "decision"
    full_dec_sub["total_cost_usd"] = full_dec_sub["t1_cost_usd"]
    full_dec_sub["write_back_poison"] = 0
    full_dec_sub["benchmark_split"] = "legacy_24_tasks"
    full_dec_sub.attrs["benchmark_split"] = "legacy_24_tasks"

    mixed_sub = _seed_filter_or_all(s3_df)
    mixed_sub["total_cost_usd"] = mixed_sub["t1_cost_usd"]
    mixed_sub["benchmark_split"] = "legacy_24_tasks"
    mixed_sub.attrs["benchmark_split"] = "legacy_24_tasks"

    ours_base = s4_df[s4_df["method"] == "cascade_full_t0_t1_t2"] if "method" in s4_df.columns else s4_df
    ours_sub = _seed_filter_or_all(ours_base)
    ours_sub["benchmark_split"] = "heldout_50_families"
    ours_sub.attrs["benchmark_split"] = "heldout_50_families"

    return {
        "naive": naive_sub,
        "full_decision": full_dec_sub,
        "mixed": mixed_sub,
        "mixed_llm_reasoner": ours_sub,
    }


def _place_margin_labels(
    ax_main: plt.Axes,
    items: List[Tuple[float, str, str, bool]],
    axis: str,
    min_sep: float,
    lim: Tuple[float, float],
    is_log: bool = False,
) -> None:
    """Place non-overlapping colored projection labels on the left (y) or bottom (x) axis."""
    if not items:
        return
    lo, hi = lim
    if is_log:
        pos_fn = lambda v: np.log10(max(v, 1e-12))
        inv_fn = lambda u: 10.0 ** u
        u_lo, u_hi = pos_fn(lo), pos_fn(hi)
    else:
        pos_fn = lambda v: v
        inv_fn = lambda u: u
        u_lo, u_hi = lo, hi

    span = max(u_hi - u_lo, 1e-9)
    min_gap = min_sep * span
    sorted_items = sorted(items, key=lambda t: pos_fn(t[0]))
    placed_u: List[float] = []
    for val, _, _, _ in sorted_items:
        u = pos_fn(val)
        if placed_u and u - placed_u[-1] < min_gap:
            u = placed_u[-1] + min_gap
        placed_u.append(u)
    if placed_u[-1] > u_hi - 0.02 * span:
        shift = placed_u[-1] - (u_hi - 0.02 * span)
        placed_u = [u - shift for u in placed_u]
        for i in range(len(placed_u) - 2, -1, -1):
            if placed_u[i + 1] - placed_u[i] < min_gap:
                placed_u[i] = placed_u[i + 1] - min_gap

    ax_main.tick_params(
        axis=axis,
        which="both",
        labelbottom=False if axis == "x" else None,
        labelleft=False if axis == "y" else None,
    )

    for (val, text, color, is_bold), u_lbl in zip(sorted_items, placed_u):
        lbl_pos = inv_fn(u_lbl)
        if axis == "y":
            ax_main.annotate(
                text,
                xy=(0.0, val),
                xycoords=("axes fraction", "data"),
                xytext=(-0.025, lbl_pos),
                textcoords=("axes fraction", "data"),
                ha="right",
                va="center",
                fontsize=6.8,
                fontweight="bold" if is_bold else "normal",
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.55, "alpha": 0.75} if abs(u_lbl - pos_fn(val)) > 0.008 * span else None,
                clip_on=False,
            )
        else:
            ax_main.annotate(
                text,
                xy=(val, 0.0),
                xycoords=("data", "axes fraction"),
                xytext=(lbl_pos, -0.03),
                textcoords=("data", "axes fraction"),
                ha="center",
                va="top",
                fontsize=6.8,
                fontweight="bold" if is_bold else "normal",
                color=color,
                arrowprops={"arrowstyle": "-", "color": color, "lw": 0.55, "alpha": 0.75} if abs(u_lbl - pos_fn(val)) > 0.008 * span else None,
                clip_on=False,
            )


def plot_paper_fig1a_progression_hit_rate(
    core4: Dict[str, pd.DataFrame],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.1, 2.55), layout="constrained")
    tiers = ["easy", "medium", "hard"]
    x = np.arange(len(tiers), dtype=float)
    w = 0.19

    for idx, key in enumerate(CORE4_ORDER):
        df_m = core4[key]
        means, yerr_lo, yerr_hi = [], [], []
        for t in tiers:
            sub_t = df_m[df_m["difficulty"] == t]
            if len(sub_t) == 0:
                means.append(0.0)
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)
                continue
            ci = bootstrap_ci((sub_t["top1_hit"] * 100.0).tolist(), n_resamples=1000, seed=42)
            means.append(ci.mean)
            yerr_lo.append(max(0.0, ci.mean - ci.lower))
            yerr_hi.append(max(0.0, ci.upper - ci.mean))

        bars = ax.bar(
            x + (idx - 1.5) * w,
            means,
            w,
            yerr=[yerr_lo, yerr_hi],
            capsize=2.2,
            error_kw={"lw": 0.8, "color": INK},
            label=CORE4_LABELS[key],
            color=CORE4_COLORS[key],
            edgecolor=INK,
            linewidth=0.5,
            zorder=4 if key == "mixed_llm_reasoner" else 3,
        )
        for t_idx, bar in enumerate(bars):
            bx = bar.get_x() + bar.get_width() / 2.0
            ax.text(
                bx,
                means[t_idx] + yerr_hi[t_idx] + 1.1,
                f"{means[t_idx]:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.4,
                fontweight="bold" if key == "mixed_llm_reasoner" else "normal",
                color=CORE4_COLORS[key],
            )

    ax.set_xticks(x, ["Easy", "Medium", "Hard"])
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_ylabel("Top-1 Hit Rate (%)")
    ax.set_xlabel("Task Difficulty Tier")
    ax.set_ylim(55.0, 105.0)
    _style_ax(ax)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    return _save_fig(fig, out_dir / "fig1a_progression_hit_rate", dpi=dpi)


def plot_paper_fig1b_progression_regret(
    core4: Dict[str, pd.DataFrame],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.65), layout="constrained")
    tiers = ["easy", "medium", "hard"]
    x = np.arange(len(tiers), dtype=float)
    y_items: List[Tuple[float, str, str, bool]] = []

    for key in CORE4_ORDER:
        df_m = core4[key]
        reg_means = [
            float(df_m[df_m["difficulty"] == t]["regret"].mean())
            if len(df_m[df_m["difficulty"] == t]) > 0
            else 0.0
            for t in tiers
        ]
        is_ours = key == "mixed_llm_reasoner"
        ax.plot(
            x,
            reg_means,
            marker=CORE4_MARKERS[key],
            color=CORE4_COLORS[key],
            linestyle="--" if key == "naive" else "-",
            lw=2.0 if is_ours else 1.4,
            markersize=7.0 if is_ours else 4.8,
            label=CORE4_LABELS[key],
            zorder=8 if is_ours else 4,
        )
        ax.plot([-0.2, x[2]], [reg_means[2], reg_means[2]], linestyle=":", color=CORE4_COLORS[key], lw=0.8, alpha=0.75, zorder=2)
        y_items.append((reg_means[2], f"{reg_means[2]:.4f}", CORE4_COLORS[key], is_ours))

    ax.set_xticks(x, ["Easy", "Medium", "Hard"])
    ax.set_xlim(-0.2, 2.2)
    ax.set_ylabel(r"Mean Regret ($\downarrow$)", labelpad=30)
    ax.set_xlabel("Task Difficulty Tier")
    ax.set_ylim(-0.001, 0.030)
    _style_ax(ax)
    _place_margin_labels(ax, y_items, axis="y", min_sep=0.09, lim=(-0.001, 0.030))

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=7.0)
    return _save_fig(fig, out_dir / "fig1b_progression_regret", dpi=dpi)


def _pareto_points(core4: Dict[str, pd.DataFrame], s4_df: pd.DataFrame) -> Tuple[Dict[str, Tuple[float, float, float, float]], Tuple[float, float, float, float]]:
    pts: Dict[str, Tuple[float, float, float, float]] = {}
    for key in CORE4_ORDER:
        df_m = core4[key]
        warm = df_m[df_m["pass_kind"] == "warm"]
        hard = df_m[df_m["difficulty"] == "hard"]
        cost_1k = max(float(df_m["total_cost_usd"].mean() * 1000.0) if len(df_m) else 0.001, 0.001)
        hard_top1 = float(hard["top1_hit"].mean() * 100.0) if len(hard) else (float(df_m["top1_hit"].mean() * 100.0) if len(df_m) else 0.0)
        warm_p50 = float(warm["latency_ms"].median()) if len(warm) else (float(df_m["latency_ms"].median()) if len(df_m) else 1.0)
        reg = float(df_m["regret"].mean()) if len(df_m) else 0.0
        pts[key] = (cost_1k, hard_top1, max(warm_p50, 0.01), reg)
    t2_df = s4_df[s4_df["method"] == "agent_full_t2"]
    if len(t2_df) == 0:
        t2_tuple = (0.1, 0.0, 10.0, 0.0)
    else:
        t2_hard = t2_df.loc[t2_df["difficulty"] == "hard", "top1_hit"]
        t2_warm = t2_df.loc[t2_df["pass_kind"] == "warm", "latency_ms"]
        t2_tuple = (
            max(float(t2_df["total_cost_usd"].mean() * 1000.0), 0.001),
            float(t2_hard.mean() * 100.0) if len(t2_hard) else float(t2_df["top1_hit"].mean() * 100.0),
            max(float(t2_warm.median()) if len(t2_warm) else float(t2_df["latency_ms"].median()), 0.01),
            float(t2_df["regret"].mean()),
        )
    return pts, t2_tuple


def plot_paper_fig2a_pareto_cost_accuracy(
    core4: Dict[str, pd.DataFrame],
    s4_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.75), layout="constrained")
    pts, (t2_cost, t2_hard, _, _) = _pareto_points(core4, s4_df)

    xlim = (0.0007, 1.0)
    ylim = (67.5, 94.5)
    x_items: List[Tuple[float, str, str, bool]] = []
    y_items: List[Tuple[float, str, str, bool]] = []

    for key in CORE4_ORDER:
        c, h, _, _ = pts[key]
        is_ours = key == "mixed_llm_reasoner"
        col = CORE4_COLORS[key]
        ax.scatter(c, h, color=col, marker=CORE4_MARKERS[key], s=115 if is_ours else 48, edgecolors=INK, linewidths=0.6, label=CORE4_LABELS[key], zorder=10 if is_ours else 5)
        ax.plot([c, c], [ylim[0], h], linestyle=":", color=col, lw=0.75, alpha=0.75, zorder=2)
        ax.plot([xlim[0], c], [h, h], linestyle=":", color=col, lw=0.75, alpha=0.75, zorder=2)
        c_lbl = "$0" if key == "naive" else f"${c:.3f}"
        x_items.append((c, c_lbl, col, is_ours))
        y_items.append((h, f"{h:.1f}%", col, is_ours))

    ax.scatter(t2_cost, t2_hard, color="#CC3311", marker="D", s=44, edgecolors=INK, linewidths=0.6, label="Pure Tier 2 LLM", zorder=4)
    ax.plot([t2_cost, t2_cost], [ylim[0], t2_hard], linestyle=":", color="#CC3311", lw=0.75, alpha=0.75, zorder=2)
    ax.plot([xlim[0], t2_cost], [t2_hard, t2_hard], linestyle=":", color="#CC3311", lw=0.75, alpha=0.75, zorder=2)
    x_items.append((t2_cost, f"${t2_cost:.3f}", "#CC3311", False))
    y_items.append((t2_hard, f"{t2_hard:.1f}%", "#CC3311", False))

    ours_c, ours_h, _, _ = pts["mixed_llm_reasoner"]
    ax.text(
        0.025,
        75.5,
        f"{t2_cost / max(ours_c, 1e-6):.0f}x cheaper vs Pure T2\n(USD {ours_c:.3f} vs {t2_cost:.3f})",
        fontsize=6.8,
        fontweight="bold",
        color=CORE4_COLORS["mixed_llm_reasoner"],
        ha="left",
        va="center",
    )

    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("API Cost (USD / 1k queries, log)", labelpad=16)
    ax.set_ylabel("Hard Top-1 Accuracy (%)", labelpad=26)
    _style_ax(ax)
    _place_margin_labels(ax, x_items, axis="x", min_sep=0.14, lim=xlim, is_log=True)
    _place_margin_labels(ax, y_items, axis="y", min_sep=0.09, lim=ylim, is_log=False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=6.6)
    return _save_fig(fig, out_dir / "fig2a_pareto_cost_accuracy", dpi=dpi)


def plot_paper_fig2b_pareto_latency_regret(
    core4: Dict[str, pd.DataFrame],
    s4_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.75), layout="constrained")
    pts, (_, _, t2_lat, t2_reg) = _pareto_points(core4, s4_df)

    xlim = (6.0, 1600.0)
    ylim = (-0.0008, 0.0132)
    x_items: List[Tuple[float, str, str, bool]] = []
    y_items: List[Tuple[float, str, str, bool]] = []

    for key in CORE4_ORDER:
        _, _, lat, reg = pts[key]
        is_ours = key == "mixed_llm_reasoner"
        col = CORE4_COLORS[key]
        ax.scatter(lat, reg, color=col, marker=CORE4_MARKERS[key], s=115 if is_ours else 48, edgecolors=INK, linewidths=0.6, label=CORE4_LABELS[key], zorder=10 if is_ours else 5)
        ax.plot([lat, lat], [ylim[0], reg], linestyle=":", color=col, lw=0.75, alpha=0.75, zorder=2)
        ax.plot([xlim[0], lat], [reg, reg], linestyle=":", color=col, lw=0.75, alpha=0.75, zorder=2)
        if key != "naive":
            x_items.append((lat, f"{lat:.1f}" if lat < 100 else f"{lat:.0f}", col, is_ours))
        y_items.append((reg, f"{reg:.4f}", col, is_ours))

    ax.scatter(t2_lat, t2_reg, color="#CC3311", marker="D", s=44, edgecolors=INK, linewidths=0.6, label="Pure Tier 2 LLM", zorder=4)
    ax.plot([t2_lat, t2_lat], [ylim[0], t2_reg], linestyle=":", color="#CC3311", lw=0.75, alpha=0.75, zorder=2)
    ax.plot([xlim[0], t2_lat], [t2_reg, t2_reg], linestyle=":", color="#CC3311", lw=0.75, alpha=0.75, zorder=2)
    x_items.append((t2_lat, f"{t2_lat:.0f}", "#CC3311", False))
    y_items.append((t2_reg, f"{t2_reg:.4f}", "#CC3311", False))

    ours_lat = max(pts["mixed_llm_reasoner"][2], 1e-6)
    dec_lat = pts["full_decision"][2]
    ax.text(
        26.0,
        0.0108,
        f"{dec_lat / ours_lat:.0f}x faster vs Full Decision\n{t2_lat / ours_lat:.0f}x faster vs Pure T2",
        fontsize=6.8,
        fontweight="bold",
        color=CORE4_COLORS["mixed_llm_reasoner"],
        ha="left",
        va="center",
    )

    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_xticks([10, 100, 1000])
    ax.set_ylim(*ylim)
    ax.set_xlabel("Warm P50 Latency (ms, log)", labelpad=16)
    ax.set_ylabel(r"Mean Regret ($\downarrow$)", labelpad=30)
    _style_ax(ax)
    _place_margin_labels(ax, x_items, axis="x", min_sep=0.14, lim=xlim, is_log=True)
    _place_margin_labels(ax, y_items, axis="y", min_sep=0.09, lim=ylim, is_log=False)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False, fontsize=6.6)
    return _save_fig(fig, out_dir / "fig2b_pareto_latency_regret", dpi=dpi)


def plot_paper_fig3a_calibration_reliability(
    heldout_cal: Dict[str, object],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.6), layout="constrained")

    ax.plot([0, 1], [0, 1], linestyle="--", color="#666666", lw=1.0, label="Ideal (y=x)", zorder=2)
    pre_bins = heldout_cal.get("pre_bins", [])
    post_bins = heldout_cal.get("post_bins", [])
    if pre_bins:
        ax.plot(
            [b["pred_acc"] for b in pre_bins],
            [b["emp_acc"] for b in pre_bins],
            marker="s",
            color="#D97724",
            lw=1.6,
            markersize=4.8,
            label=f"Pre-cal (ECE={float(heldout_cal['pre_ece']):.4f}, Brier={float(heldout_cal['pre_brier']):.4f})",
            zorder=4,
        )
    if post_bins:
        ax.plot(
            [b["pred_acc"] for b in post_bins],
            [b["emp_acc"] for b in post_bins],
            marker="*",
            linestyle="none" if len(post_bins) == 1 else "-",
            color="#004488",
            lw=2.2,
            markersize=9.5,
            label=f"Post-Isotonic (ECE={float(heldout_cal['post_ece']):.4f}, Brier={float(heldout_cal['post_brier']):.4f})",
            zorder=6,
        )
    ax.set_xlabel("Predicted Top-1 Probability")
    ax.set_ylabel("Empirical Top-1 Accuracy")
    ax.set_xlim(0.38, 1.02)
    ax.set_ylim(0.38, 1.04)
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, facecolor="white", framealpha=0.92, edgecolor="none")
    _style_ax(ax)
    return _save_fig(fig, out_dir / "fig3a_calibration_reliability", dpi=dpi)


def plot_paper_fig3b_crc_cache_safety(
    locked: Dict[str, object],
    cal_df: pd.DataFrame,
    s3_df: pd.DataFrame,
    s4_df: pd.DataFrame,
    test_seeds: List[int],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.6), layout="constrained")

    s3_hard_hits = s3_df[
        (s3_df["pool_seed"].isin(test_seeds))
        & (s3_df["pass_kind"] == "warm")
        & (s3_df["tier_used"] == "index")
        & (s3_df["difficulty"] == "hard")
    ]
    ungated_poison = float(s3_hard_hits["write_back_poison"].mean() * 100.0) if len(s3_hard_hits) else 0.0

    tau_t0 = float(locked["tau_t0_star"])
    tau_t1 = float(locked["tau_t1_star"])
    gated = cal_df[(cal_df["write_back_policy"] == "gated") & (cal_df["tau_t0"] == tau_t0) & (cal_df["tau_t1"] == tau_t1)]

    def _cal_poison_for_tau(tau_val: float) -> float:
        if len(gated) == 0:
            return float(locked["write_back_poison_rate"]) * 100.0
        idx_min = (gated["tau_write"] - tau_val).abs().idxmin()
        return float(gated.loc[idx_min, "write_back_poison_rate"] * 100.0)

    p_a05 = _cal_poison_for_tau(float(locked["tau_write_crc_alpha_005"]))
    p_a02 = _cal_poison_for_tau(float(locked["tau_write_crc_alpha_002"]))
    p_a01 = _cal_poison_for_tau(float(locked["tau_write_crc_alpha_001"]))

    s4_warm_hits = s4_df[
        (s4_df["method"] == "cascade_full_t0_t1_t2")
        & (s4_df["pass_kind"] == "warm")
        & (s4_df["tier_used"] == "index")
    ]
    test_poison = float(s4_warm_hits["write_back_poison"].mean() * 100.0) if len(s4_warm_hits) else 0.0

    labels = ["CRC\n$\\alpha=0.05$", "CRC\n$\\alpha=0.02$", "CRC\n$\\alpha=0.01$", "Ours Test\n($\\alpha=0.05$)"]
    vals = [p_a05, p_a02, p_a01, test_poison]
    colors = ["#D97724", "#4477AA", "#225588", "#004488"]
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, vals, width=0.55, color=colors, edgecolor=INK, linewidth=0.5, zorder=3)
    ax.bar_label(bars, fmt="%.2f%%", fontsize=7.2, padding=3)
    ax.set_xticks(x_pos, labels, fontsize=7.2)
    ax.set_ylabel("Warm Cache Poison Rate (%)")
    ax.set_xlabel("Gated Write-Back Configuration")
    ax.set_ylim(0, max(max(vals) * 1.35, 0.34))
    _style_ax(ax)

    return _save_fig(fig, out_dir / "fig3b_crc_cache_safety", dpi=dpi)


def plot_paper_fig4a_paraphrase_hit_rate(
    s4_df: pd.DataFrame,
    para_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")

    streams = ["Verbatim Warm", "Paraphrased Warm"]
    methods = ["cascade_full_t0_t1_t2", "exact_hash_t0_t1_t2"]
    lbls = {"cascade_full_t0_t1_t2": "Mixed + LLM (Ours)", "exact_hash_t0_t1_t2": "Exact-Hash T0 Ablation"}
    cols = {"cascade_full_t0_t1_t2": "#004488", "exact_hash_t0_t1_t2": "#777777"}
    x = np.arange(len(streams), dtype=float)
    w = 0.34

    for idx, m in enumerate(methods):
        v_sub = s4_df[(s4_df["method"] == m) & (s4_df["pass_kind"] == "warm")]
        p_sub = para_df[para_df["method"] == m]
        v_hit = float((v_sub["tier_used"] == "index").mean() * 100.0)
        p_hit = float((p_sub["tier_used"] == "index").mean() * 100.0)
        bars = ax.bar(
            x + (idx - 0.5) * w,
            [v_hit, p_hit],
            w,
            color=cols[m],
            edgecolor=INK,
            linewidth=0.5,
            label=lbls[m],
            zorder=3,
        )
        ax.bar_label(bars, fmt="%.1f%%", fontsize=7.0, padding=2)
    ax.set_xticks(x, streams)
    ax.set_ylabel("Warm T0 Hit Rate (%)")
    ax.set_xlabel("Query Stream Type")
    ax.set_ylim(0, 82)
    _style_ax(ax)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=7.0)
    return _save_fig(fig, out_dir / "fig4a_paraphrase_hit_rate", dpi=dpi)


def plot_paper_fig4b_paraphrase_savings(
    para_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.5), layout="constrained")

    cas_p = para_df[para_df["method"] == "cascade_full_t0_t1_t2"]
    ex_p = para_df[para_df["method"] == "exact_hash_t0_t1_t2"]
    cas_lat = float(cas_p["latency_ms"].median()) if len(cas_p) else 0.0
    ex_lat = max(float(ex_p["latency_ms"].median()) if len(ex_p) else 1.0, 1e-6)
    cas_cost = float(cas_p["total_cost_usd"].mean() * 1000.0) if len(cas_p) else 0.0
    ex_cost = max(float(ex_p["total_cost_usd"].mean() * 1000.0) if len(ex_p) else 1.0, 1e-6)

    metrics_x = np.arange(2, dtype=float)
    cas_norm = [cas_lat / ex_lat * 100.0, cas_cost / ex_cost * 100.0]
    ex_norm = [100.0, 100.0]
    ax.bar(metrics_x - 0.17, cas_norm, 0.32, color="#004488", edgecolor=INK, linewidth=0.5, label="Mixed + LLM (Ours)", zorder=3)
    ax.bar(metrics_x + 0.17, ex_norm, 0.32, color="#777777", edgecolor=INK, linewidth=0.5, label="Exact-Hash T0 Ablation", zorder=3)

    ax.text(0 - 0.17, cas_norm[0] + 2.5, f"{cas_lat:.1f} ms\n(-{(1 - cas_lat/ex_lat)*100:.1f}%)", ha="center", va="bottom", fontsize=6.8, color="#004488", fontweight="bold")
    ax.text(0 + 0.17, 102.5, f"{ex_lat:.1f} ms", ha="center", va="bottom", fontsize=6.8)
    ax.text(1 - 0.17, cas_norm[1] + 2.5, f"${cas_cost:.4f}\n(-{(1 - cas_cost/ex_cost)*100:.1f}%)", ha="center", va="bottom", fontsize=6.8, color="#004488", fontweight="bold")
    ax.text(1 + 0.17, 102.5, f"${ex_cost:.4f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(metrics_x, ["Warm P50 Latency", "API Cost / 1k"])
    ax.set_ylabel("Relative to Exact Hash (%)")
    ax.set_xlabel("Paraphrased Stream Metric")
    ax.set_ylim(0, 128)
    _style_ax(ax)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=7.0)
    return _save_fig(fig, out_dir / "fig4b_paraphrase_savings", dpi=dpi)


def plot_paper_fig5_wsdream2_real_drift(
    dr_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.1, 2.85), layout="constrained")
    conds = ["global_fixed", "naive_service_id_cache", "cascade", "lookup_table"]
    cond_labels = {
        "global_fixed": "Global Fixed",
        "naive_service_id_cache": "Naive Service-ID Cache",
        "cascade": "Mixed + LLM (Ours)",
        "lookup_table": "Per-Slice Lookup Table (Oracle)",
    }
    cond_colors = {
        "global_fixed": "#D97724",
        "naive_service_id_cache": "#777777",
        "cascade": "#004488",
        "lookup_table": "#008877",
    }
    finals: Dict[str, float] = {}
    traces_mean: Dict[str, np.ndarray] = {}
    n_slices = 20
    for cond in conds:
        sub = dr_df[dr_df["condition"] == cond]
        if sub.empty:
            continue
        traces = np.vstack([np.cumsum(json.loads(s)) for s in sub["round_regrets_json"]])
        mean_cum = traces.mean(axis=0)
        traces_mean[cond] = mean_cum
        n_slices = len(mean_cum)
        rounds = np.arange(1, n_slices + 1)
        is_cas = cond == "cascade"
        ls = "--" if cond in ("global_fixed", "naive_service_id_cache") else ("-." if cond == "lookup_table" else "-")
        ax.plot(
            rounds,
            mean_cum,
            color=cond_colors[cond],
            linestyle=ls,
            linewidth=2.2 if is_cas else 1.5,
            label=cond_labels[cond],
            zorder=8 if is_cas else 4,
        )
        finals[cond] = float(mean_cum[-1])
        ax.text(
            rounds[-1] + 0.35,
            mean_cum[-1],
            f"{mean_cum[-1]:.4f}",
            va="center",
            ha="left",
            fontsize=7.2,
            color=cond_colors[cond],
            fontweight="bold" if is_cas else "normal",
        )

    if "cascade" in finals and "naive_service_id_cache" in finals:
        r_naive = finals["naive_service_id_cache"] / max(finals["cascade"], 1e-9)
        ax.annotate(
            f"{r_naive:.1f}x lower vs Naive",
            xy=(n_slices, finals["cascade"]),
            xytext=(n_slices * 0.68, 0.088),
            fontsize=7.2,
            color="#004488",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.6},
        )
    if "cascade" in finals and "global_fixed" in finals:
        r_glob = finals["global_fixed"] / max(finals["cascade"], 1e-9)
        ax.annotate(
            f"{r_glob:.1f}x lower vs Global Fixed",
            xy=(n_slices, finals["global_fixed"]),
            xytext=(n_slices * 0.56, 0.51),
            fontsize=7.2,
            color="#D97724",
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#D97724", "lw": 0.6},
        )

    ax.set_xlabel(f"Real WS-DREAM #2 Time Slice (1 to {n_slices})")
    ax.set_ylabel("Mean Cumulative Drift Regret")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlim(1, n_slices + 2.4)
    ax.set_ylim(-0.015, 0.60)
    _style_ax(ax)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False)
    return _save_fig(fig, out_dir / "fig5_wsdream2_real_drift", dpi=dpi)


def _bold_best_latex(df: pd.DataFrame, higher_is_better: Dict[str, Optional[bool]]) -> str:
    cols = list(df.columns)
    best_idx: Dict[str, Optional[int]] = {}
    for c in cols:
        hib = higher_is_better.get(c)
        if hib is None:
            best_idx[c] = None
            continue
        nums = pd.to_numeric(df[c].astype(str).str.replace(r"\[.*?\]", "", regex=True).str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")
        if nums.notna().any():
            best_idx[c] = int(nums.idxmax() if hib else nums.idxmin())
        else:
            best_idx[c] = None

    lines = [
        r"\begin{tabular}{" + "l" + "r" * (len(cols) - 1) + "}",
        r"\toprule",
        " & ".join(c.replace("_", r"\_").replace("%", r"\%") for c in cols) + r" \\",
        r"\midrule",
    ]
    for idx, row in df.iterrows():
        cells = []
        for c in cols:
            val = str(row[c]).replace("_", r"\_").replace("%", r"\%").replace("$", r"\$").replace("->", r"$\to$")
            if best_idx.get(c) == idx:
                val = r"\textbf{" + val + "}"
            cells.append(val)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def plot_paper_fig6_scalability(
    sc_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    cond_meta = (
        ("cascade", "Cascade (T0+T1+T2)", "#004488", "*"),
        ("mcdm_only", "MCDM Only (Ref.)", "#009988", "s"),
    )
    for cond, lbl, col, mk in cond_meta:
        sub = sc_df[sc_df["condition"] == cond]
        if sub.empty:
            continue
        grp = sub.groupby("pool_size", as_index=True).agg(
            lat_p50=("latency_ms", "median"),
            mean_reg=("regret", "mean"),
        ).sort_index()
        ax1.plot(grp.index, grp["lat_p50"], marker=mk, color=col, lw=1.8, label=lbl)
        ax2.plot(grp.index, grp["mean_reg"], marker=mk, color=col, lw=1.8, label=lbl)
    ax1.set_xscale("log")
    ax1.set_xlabel("Candidate Pool Size (N, log)")
    ax1.set_ylabel("Median Latency (ms)")
    _style_ax(ax1)
    _panel_tag(ax1, "A")
    ax2.set_xscale("log")
    ax2.set_xlabel("Candidate Pool Size (N, log)")
    ax2.set_ylabel("Mean Regret")
    _style_ax(ax2)
    _panel_tag(ax2, "B")
    handles, labels = ax1.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=7.0)
    return _save_fig(fig, out_dir / "fig6_stage4_scalability", dpi=dpi)


def plot_paper_fig7_missingness(
    miss_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(5.2, 2.65), layout="constrained")
    slices = []
    for _, row in miss_df[["missingness_type", "missing_fraction"]].drop_duplicates().sort_values(["missingness_type", "missing_fraction"]).iterrows():
        m_type = str(row["missingness_type"])
        frac = float(row["missing_fraction"])
        sub = miss_df[(miss_df["missingness_type"] == m_type) & (miss_df["missing_fraction"] == frac)]
        lbl = "Clean" if m_type == "clean" else f"{m_type.upper()} {int(round(frac * 100))}%"
        slices.append((lbl, float(sub["regret"].mean()), m_type))
    x = np.arange(len(slices), dtype=float)
    cols = ["#004488" if t == "clean" else ("#009988" if t == "mcar" else "#CC3311") for _, _, t in slices]
    vals = [v for _, v, _ in slices]
    bars = ax.bar(x, vals, width=0.55, color=cols, edgecolor=INK, linewidth=0.5, zorder=3)
    ax.bar_label(bars, fmt="%.4f", fontsize=7.0, padding=2)
    ax.set_xticks(x, [lbl for lbl, _, _ in slices], fontsize=7.2)
    ax.set_ylabel("Mean Regret")
    ax.set_xlabel("Missingness Regime")
    ax.set_ylim(0, max(vals) * 1.28 if vals and max(vals) > 0 else 0.05)
    _style_ax(ax)
    return _save_fig(fig, out_dir / "fig7_stage4_missingness", dpi=dpi)


def plot_paper_fig8_online_stream(
    onl_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    x = onl_df["request_idx"].to_numpy(dtype=float)
    if "rolling_t0_pct" in onl_df.columns:
        ax1.plot(x, onl_df["rolling_t0_pct"], color="#004488", lw=1.6, label="Tier 0 (%)")
    if "rolling_t1_pct" in onl_df.columns:
        ax1.plot(x, onl_df["rolling_t1_pct"], color="#009988", lw=1.6, label="Tier 1 (%)")
    if "rolling_t2_pct" in onl_df.columns:
        ax1.plot(x, onl_df["rolling_t2_pct"], color="#CC3311", lw=1.6, label="Tier 2 (%)")
    ax1.set_xlabel("Stream Request Index")
    ax1.set_ylabel("Rolling Tier Share (%)")
    ax1.set_ylim(-3, 105)
    ax1.legend(loc="best", fontsize=6.8)
    _style_ax(ax1)
    _panel_tag(ax1, "A")

    if "cumulative_cost_savings_pct" in onl_df.columns:
        ax2.plot(x, onl_df["cumulative_cost_savings_pct"], color="#004488", lw=1.8, label="Cumulative Savings (%)")
    ax2.set_xlabel("Stream Request Index")
    ax2.set_ylabel("Cost Savings vs T2 (%)")
    _style_ax(ax2)
    _panel_tag(ax2, "B")
    return _save_fig(fig, out_dir / "fig8_stage4_online_stream", dpi=dpi)


def export_paper_tables(
    core4: Dict[str, pd.DataFrame],
    s1_abl: pd.DataFrame,
    s4_df: pd.DataFrame,
    para_df: pd.DataFrame,
    dr_df: pd.DataFrame,
    locked: Dict[str, object],
    heldout_cal: Dict[str, object],
    sig_tests: Dict[str, object],
    stab_df: Optional[pd.DataFrame],
    fb_summary: Dict[str, object],
    out_dir: Path,
    stage4_summary: Optional[Dict[str, object]] = None,
    sc_df: Optional[pd.DataFrame] = None,
    miss_df: Optional[pd.DataFrame] = None,
    onl_df: Optional[pd.DataFrame] = None,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    s4_sum = stage4_summary or {}
    hv_map = s4_sum.get("pareto_hypervolume", {}) if isinstance(s4_sum.get("pareto_hypervolume"), dict) else {}
    sig_map = s4_sum.get("family_clustered_significance", {}) if isinstance(s4_sum.get("family_clustered_significance"), dict) else {}

    wil = sig_tests.get("wilcoxon_vs_mixed_llm_reasoner", {})
    t1_rows = []
    for key in CORE4_ORDER:
        df_m = core4[key]
        if len(df_m) == 0:
            continue
        hard = df_m[df_m["difficulty"] == "hard"]
        warm = df_m[df_m["pass_kind"] == "warm"]
        hits = warm[warm["tier_used"] == "index"]
        poison = float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0
        ci_top1 = bootstrap_ci(df_m["top1_hit"].tolist(), n_resamples=1000, seed=42)
        ci_hard = bootstrap_ci(hard["top1_hit"].tolist(), n_resamples=1000, seed=42) if len(hard) else ci_top1
        ci_reg = bootstrap_ci(df_m["regret"].tolist(), n_resamples=1000, seed=42)
        sig_mark = ""
        if key in wil:
            p_h = float(wil[key]["hard_top1_p"])
            sig_mark = "**" if p_h < 0.01 else ("*" if p_h < 0.05 else "")
        split_tag = "Held-Out (50 families)" if key == "mixed_llm_reasoner" else "Legacy (24 tasks)"
        t1_rows.append(
            {
                "Approach": CORE4_LABELS[key],
                "Split": split_tag,
                "Overall Top-1 (95% CI)": f"{ci_top1.mean:.4f} [{ci_top1.lower:.4f}, {ci_top1.upper:.4f}]",
                "Hard Top-1 (95% CI)": f"{ci_hard.mean:.4f} [{ci_hard.lower:.4f}, {ci_hard.upper:.4f}]{sig_mark}",
                "Mean Regret (95% CI)": f"{ci_reg.mean:.4f} [{ci_reg.lower:.4f}, {ci_reg.upper:.4f}]",
                "Warm P50 (ms)": f"{float(warm['latency_ms'].median()) if len(warm) else float(df_m['latency_ms'].median()):.1f}",
                "Cost/1k (USD)": f"${float(df_m['total_cost_usd'].mean() * 1000.0):.4f}",
                "Warm Poison (%)": f"{poison:.2f}",
            }
        )
    t2_ref = s4_df[s4_df["method"] == "agent_full_t2"]
    if len(t2_ref) > 0:
        t2_hard = t2_ref[t2_ref["difficulty"] == "hard"]
        t2_warm = t2_ref[t2_ref["pass_kind"] == "warm"]
        ci_t2_1 = bootstrap_ci(t2_ref["top1_hit"].tolist(), n_resamples=1000, seed=42)
        ci_t2_h = bootstrap_ci(t2_hard["top1_hit"].tolist(), n_resamples=1000, seed=42) if len(t2_hard) else ci_t2_1
        ci_t2_r = bootstrap_ci(t2_ref["regret"].tolist(), n_resamples=1000, seed=42)
        t1_rows.append(
            {
                "Approach": "Pure Tier 2 LLM (Ref.)",
                "Split": "Held-Out (50 families)",
                "Overall Top-1 (95% CI)": f"{ci_t2_1.mean:.4f} [{ci_t2_1.lower:.4f}, {ci_t2_1.upper:.4f}]",
                "Hard Top-1 (95% CI)": f"{ci_t2_h.mean:.4f} [{ci_t2_h.lower:.4f}, {ci_t2_h.upper:.4f}]",
                "Mean Regret (95% CI)": f"{ci_t2_r.mean:.4f} [{ci_t2_r.lower:.4f}, {ci_t2_r.upper:.4f}]",
                "Warm P50 (ms)": f"{float(t2_warm['latency_ms'].median()) if len(t2_warm) else float(t2_ref['latency_ms'].median()):.1f}",
                "Cost/1k (USD)": f"${float(t2_ref['total_cost_usd'].mean() * 1000.0):.4f}",
                "Warm Poison (%)": "0.00",
            }
        )
    t1_df = pd.DataFrame(t1_rows)
    t1_tex = out_dir / "table1_main_comparison.tex"
    t1_df.to_csv(out_dir / "table1_main_comparison.csv", index=False)
    t1_tex.write_text(
        _bold_best_latex(
            t1_df,
            {
                "Approach": None,
                "Split": None,
                "Overall Top-1 (95% CI)": True,
                "Hard Top-1 (95% CI)": True,
                "Mean Regret (95% CI)": False,
                "Warm P50 (ms)": False,
                "Cost/1k (USD)": False,
                "Warm Poison (%)": False,
            },
        ),
        encoding="utf-8",
    )
    written.append(t1_tex)

    t2_candidates = (
        ("cascade_full_t0_t1_t2", "Mixed + LLM Reasoner (Ours)"),
        ("cascade_cost_matched_tau", "Cascade Cost-Matched"),
        ("exact_hash_t0_t1_t2", "Exact-Hash T0 Ablation"),
        ("margin_router_t0_t2", "Margin Router (T0->T2)"),
        ("cascade_local_t1_t2", "Cascade Local (T1+T2)"),
        ("supervised_ridge_t1", "Supervised Ridge (T1)"),
        ("non_decoupled_llm_cascade", "Non-Decoupled LLM Cascade"),
        ("direct_weight_ood_ablation", "Direct Weight (No Archetypes)"),
        ("agent_full_t2", "Pure Tier 2 LLM (Ref.)"),
    )
    t2_rows = []
    for m, label in t2_candidates:
        sub = s4_df[s4_df["method"] == m]
        if len(sub) == 0:
            continue
        warm = sub[sub["pass_kind"] == "warm"]
        hits = warm[warm["tier_used"] == "index"]
        poison = float(hits["write_back_poison"].mean() * 100.0) if len(hits) else 0.0
        fb = float(fb_summary.get(m, {}).get("fallback_rate", 0.0) * 100.0)
        p_sub = para_df[para_df["method"] == m] if not para_df.empty else pd.DataFrame()
        p_hit = f"{float((p_sub['tier_used'] == 'index').mean() * 100.0):.1f}%" if len(p_sub) else "—"
        hv_val = hv_map.get(m)
        sig_entry = sig_map.get(m, {})
        p_holm_val = sig_entry.get("p_holm") if isinstance(sig_entry, dict) else None
        cd_val = sig_entry.get("cliffs_delta") if isinstance(sig_entry, dict) else None
        t2_rows.append(
            {
                "Variant": label,
                "Overall Top-1": f"{float(sub['top1_hit'].mean()):.4f}",
                "Warm P50 (ms)": f"{float(warm['latency_ms'].median()) if len(warm) else float(sub['latency_ms'].median()):.1f}",
                "Cost/1k (USD)": f"${float(sub['total_cost_usd'].mean() * 1000.0):.4f}",
                "Para. T0 Hit": p_hit,
                "Poison (%)": f"{poison:.2f}",
                "Fallback (%)": f"{fb:.2f}",
                "Pareto HV": f"{float(hv_val):.4f}" if hv_val is not None else "—",
                "p_holm": f"{float(p_holm_val):.4g}" if p_holm_val is not None else "—",
                "Cliff's d": f"{float(cd_val):.3f}" if cd_val is not None else "—",
            }
        )
    if not s1_abl.empty and "embedder_model" in s1_abl.columns and "method" in s1_abl.columns:
        bge_sub = s1_abl[(s1_abl["embedder_model"] == "BAAI/bge-small-en-v1.5") & (s1_abl["method"] == "local_embed_nearest")]
        if len(bge_sub) > 0:
            t2_rows.append(
                {
                    "Variant": "BGE-small Nearest (Embedder)",
                    "Overall Top-1": f"{float(bge_sub['top1_hit'].mean()):.4f}",
                    "Warm P50 (ms)": f"{float(bge_sub['latency_ms'].median()):.1f}",
                    "Cost/1k (USD)": "$0.0000",
                    "Para. T0 Hit": "—",
                    "Poison (%)": "0.00",
                    "Fallback (%)": "0.00",
                    "Pareto HV": "—",
                    "p_holm": "—",
                    "Cliff's d": "—",
                }
            )
    t2_df = pd.DataFrame(t2_rows)
    t2_tex = out_dir / "table2_ablations_and_calibration.tex"
    t2_df.to_csv(out_dir / "table2_ablations_and_calibration.csv", index=False)
    t2_tex.write_text(
        _bold_best_latex(
            t2_df,
            {
                "Variant": None,
                "Overall Top-1": True,
                "Warm P50 (ms)": False,
                "Cost/1k (USD)": False,
                "Para. T0 Hit": True,
                "Poison (%)": False,
                "Fallback (%)": False,
                "Pareto HV": True,
                "p_holm": None,
                "Cliff's d": None,
            },
        ),
        encoding="utf-8",
    )
    written.append(t2_tex)

    if hv_map or sig_map:
        lat_map = s4_sum.get("latency_stats", {}) if isinstance(s4_sum.get("latency_stats"), dict) else {}
        comp_map = s4_sum.get("composite_regret_profiles", {}) if isinstance(s4_sum.get("composite_regret_profiles"), dict) else {}
        t5_rows = []
        for m, label in t2_candidates:
            if m not in hv_map and m not in sig_map:
                continue
            lat_e = lat_map.get(m, {}) if isinstance(lat_map.get(m), dict) else {}
            comp_e = comp_map.get(m, {}) if isinstance(comp_map.get(m), dict) else {}
            sig_e = sig_map.get(m, {}) if isinstance(sig_map.get(m), dict) else {}
            t5_rows.append(
                {
                    "Method": label,
                    "Pareto HV": f"{float(hv_map[m]):.4f}" if m in hv_map else "—",
                    "P95 (ms)": f"{float(lat_e['p95_ms']):.1f}" if "p95_ms" in lat_e else "—",
                    "P99 (ms)": f"{float(lat_e['p99_ms']):.1f}" if "p99_ms" in lat_e else "—",
                    "Cost-First": f"{float(comp_e['cost_first']):.4f}" if "cost_first" in comp_e else "—",
                    "Accuracy-First": f"{float(comp_e['accuracy_first']):.4f}" if "accuracy_first" in comp_e else "—",
                    "p_holm": f"{float(sig_e['p_holm']):.4g}" if "p_holm" in sig_e else "—",
                    "Cliff's d": f"{float(sig_e['cliffs_delta']):.3f}" if "cliffs_delta" in sig_e else "—",
                }
            )
        if t5_rows:
            t5_df = pd.DataFrame(t5_rows)
            t5_csv = out_dir / "table5_pareto_significance.csv"
            t5_tex = out_dir / "table5_pareto_significance.tex"
            t5_df.to_csv(t5_csv, index=False)
            t5_tex.write_text(
                _bold_best_latex(
                    t5_df,
                    {
                        "Method": None,
                        "Pareto HV": True,
                        "P95 (ms)": False,
                        "P99 (ms)": False,
                        "Cost-First": False,
                        "Accuracy-First": False,
                        "p_holm": None,
                        "Cliff's d": None,
                    },
                ),
                encoding="utf-8",
            )
            written.extend([t5_csv, t5_tex])

    t3_rows = []
    for cond, label in (
        ("cascade", "Mixed + LLM Reasoner (Ours)"),
        ("lookup_table", "Per-Slice Lookup Table (Oracle)"),
        ("naive_service_id_cache", "Naive Service-ID Cache"),
        ("global_fixed", "Global Fixed"),
    ):
        sub = dr_df[dr_df["condition"] == cond]
        if sub.empty:
            continue
        traces = np.vstack([json.loads(s) for s in sub["round_regrets_json"]])
        t3_rows.append(
            {
                "Condition": label,
                "Trials": str(len(sub)),
                "Cum. Drift Regret": f"{float(sub['cumulative_drift_regret'].mean()):.4f}",
                "Mean Slice Regret": f"{float(traces.mean()):.4f}",
                "Max Slice Regret": f"{float(traces.max(axis=1).mean()):.4f}",
                "Switches": f"{float(sub['n_switches'].mean()):.1f}",
            }
        )
    t3_df = pd.DataFrame(t3_rows)
    t3_tex = out_dir / "table3_drift_summary.tex"
    t3_df.to_csv(out_dir / "table3_drift_summary.csv", index=False)
    t3_tex.write_text(
        _bold_best_latex(
            t3_df,
            {
                "Condition": None,
                "Trials": None,
                "Cum. Drift Regret": False,
                "Mean Slice Regret": False,
                "Max Slice Regret": False,
                "Switches": None,
            },
        ),
        encoding="utf-8",
    )
    written.append(t3_tex)

    regimes: Dict[str, pd.DataFrame] = {}
    if not s4_df.empty:
        is_ood_mask = s4_df["is_ood"].astype(bool) if "is_ood" in s4_df.columns else pd.Series(False, index=s4_df.index)
        id_df = s4_df[~is_ood_mask]
        ood_df = s4_df[is_ood_mask]
        if "pass_kind" in id_df.columns:
            cold_df = id_df[id_df["pass_kind"] == "cold"]
            warm_df = id_df[id_df["pass_kind"] == "warm"]
            if not cold_df.empty:
                regimes["Stable (Cold)"] = cold_df
            if not warm_df.empty:
                regimes["Stable (Warm)"] = warm_df
        elif not id_df.empty:
            regimes["Stable"] = id_df
        if not ood_df.empty:
            regimes["OOD Hard"] = ood_df
    if not para_df.empty:
        regimes["Paraphrased"] = para_df
    if not dr_df.empty:
        regimes["WS-DREAM #2 Drift"] = dr_df

    existing_ood_row: Optional[Dict[str, object]] = None
    existing_t4 = out_dir / "table4_no_query_untouched.csv"
    if "OOD Hard" not in regimes and existing_t4.exists():
        prev_t4 = pd.read_csv(existing_t4)
        if "Regime" in prev_t4.columns:
            ood_prev = prev_t4[prev_t4["Regime"] == "OOD Hard"]
            if not ood_prev.empty:
                existing_ood_row = ood_prev.iloc[0].to_dict()

    if regimes:
        t4_written = export_no_query_untouched_table(regimes, out_dir)
        if existing_ood_row is not None:
            cur_t4 = pd.read_csv(out_dir / "table4_no_query_untouched.csv")
            if "OOD Hard" not in set(cur_t4["Regime"].astype(str)):
                cur_t4 = pd.concat([cur_t4, pd.DataFrame([existing_ood_row])], ignore_index=True)
                cur_t4.to_csv(out_dir / "table4_no_query_untouched.csv", index=False)
                (out_dir / "table4_no_query_untouched.tex").write_text(
                    _bold_best_latex(
                        cur_t4,
                        {
                            "Regime": None,
                            "Queries": None,
                            "Valid Weights (%)": True,
                            "Det. Fallback (%)": False,
                            "Max Query Regret": False,
                            "P99 Latency (ms)": False,
                        },
                    ),
                    encoding="utf-8",
                )
        written.extend(t4_written)

    stress_rows: List[Dict[str, object]] = []
    if sc_df is not None and not sc_df.empty:
        for ps in sorted(sc_df["pool_size"].unique()):
            sub_c = sc_df[(sc_df["pool_size"] == ps) & (sc_df["condition"] == "cascade")]
            if not sub_c.empty:
                stress_rows.append(
                    {
                        "Suite": "Scalability",
                        "Slice": f"N={int(ps)}",
                        "Queries": str(len(sub_c)),
                        "Mean Regret": f"{float(sub_c['regret'].mean()):.4f}",
                        "P50 Latency (ms)": f"{float(sub_c['latency_ms'].median()):.2f}",
                        "Cost/1k (USD)": f"${float(sub_c['cost_usd_per_1k'].mean()):.4f}",
                    }
                )
    if miss_df is not None and not miss_df.empty:
        for (m_type, frac), grp in miss_df.groupby(["missingness_type", "missing_fraction"], sort=True):
            lbl = "Clean" if m_type == "clean" else f"{str(m_type).upper()} {int(round(float(frac) * 100))}%"
            stress_rows.append(
                {
                    "Suite": "Missingness",
                    "Slice": lbl,
                    "Queries": str(len(grp)),
                    "Mean Regret": f"{float(grp['regret'].mean()):.4f}",
                    "P50 Latency (ms)": f"{float(grp['latency_ms'].median()):.2f}",
                    "Cost/1k (USD)": f"${float(grp['cost_usd_per_1k'].mean()):.4f}",
                }
            )
    if onl_df is not None and not onl_df.empty:
        for phase, grp in onl_df.groupby("phase", sort=False):
            stress_rows.append(
                {
                    "Suite": "Online Stream",
                    "Slice": str(phase),
                    "Queries": str(len(grp)),
                    "Mean Regret": f"{float(grp['regret'].mean()):.4f}",
                    "P50 Latency (ms)": f"{float(grp['latency_ms'].median()):.2f}",
                    "Cost/1k (USD)": f"${float(grp['cost_usd_per_1k'].mean()):.4f}",
                }
            )
    if stress_rows:
        t6_df = pd.DataFrame(stress_rows)
        t6_csv = out_dir / "table6_stress_summary.csv"
        t6_tex = out_dir / "table6_stress_summary.tex"
        t6_df.to_csv(t6_csv, index=False)
        t6_tex.write_text(
            _bold_best_latex(
                t6_df,
                {
                    "Suite": None,
                    "Slice": None,
                    "Queries": None,
                    "Mean Regret": False,
                    "P50 Latency (ms)": False,
                    "Cost/1k (USD)": False,
                },
            ),
            encoding="utf-8",
        )
        written.extend([t6_csv, t6_tex])

    return written


def export_no_query_untouched_table(
    records_by_regime: Dict[str, pd.DataFrame],
    out_dir: Path,
) -> List[Path]:
    """Export the 'No Query Left Untouched' compliance table as CSV and LaTeX."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = build_no_query_untouched_table(records_by_regime)
    disp_df = pd.DataFrame(
        {
            "Regime": raw_df["regime"],
            "Queries": raw_df["n_queries"].astype(str),
            "Valid Weights (%)": raw_df["valid_weight_vectors_pct"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}"),
            "Det. Fallback (%)": raw_df["deterministic_fallback_pct"].map(lambda v: "—" if pd.isna(v) else f"{v:.2f}"),
            "Max Query Regret": raw_df["max_single_query_regret"].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}"),
            "P99 Latency (ms)": raw_df["p99_latency_ms"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        }
    )
    t4_csv = out_dir / "table4_no_query_untouched.csv"
    t4_tex = out_dir / "table4_no_query_untouched.tex"
    disp_df.to_csv(t4_csv, index=False)
    t4_tex.write_text(
        _bold_best_latex(
            disp_df,
            {
                "Regime": None,
                "Queries": None,
                "Valid Weights (%)": True,
                "Det. Fallback (%)": False,
                "Max Query Regret": False,
                "P99 Latency (ms)": False,
            },
        ),
        encoding="utf-8",
    )
    return [t4_csv, t4_tex]


def build_paper_artifacts(
    runs_dir: Path | str = "results/runs",
    figures_dir: Path | str = "results/figures/paper",
    tables_dir: Path | str = "results/tables/paper",
    dpi: int = 300,
) -> Tuple[List[Path], List[Path]]:
    r_dir, f_dir, t_dir = Path(runs_dir), Path(figures_dir), Path(tables_dir)
    s1_df = pd.read_csv(r_dir / "stage1_cloud_iaas_baselines.csv")
    s1_abl = pd.read_csv(r_dir / "stage1_cloud_iaas_embedder_ablation.csv")
    s2_df = pd.read_csv(r_dir / "stage2_cloud_iaas_decision_only.csv")
    s3_df = pd.read_csv(r_dir / "stage3_cloud_iaas_indexer_decision.csv")
    cal_df = pd.read_csv(r_dir / "stage4_calibration_grid.csv")
    s4_df = pd.read_csv(r_dir / "stage4_cloud_iaas_test.csv")
    para_df = pd.read_csv(r_dir / "stage4_cloud_iaas_paraphrase_ablation.csv")
    dr_df = pd.read_csv(r_dir / "stage4_wsdream2_real_drift.csv")
    locked = json.loads((r_dir / "stage4_locked_params.json").read_text(encoding="utf-8"))
    heldout_cal = json.loads((r_dir / "stage4_heldout_calibration.json").read_text(encoding="utf-8"))
    sig_p = t_dir / "significance_tests.json"
    sig_tests = json.loads(sig_p.read_text(encoding="utf-8")) if sig_p.exists() else {}
    sum_p = r_dir / "stage4_summary.json"
    stage4_summary = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.exists() else {}
    fb_summary = stage4_summary.get("fallback_summary", {}) if isinstance(stage4_summary, dict) else {}
    stab_p = r_dir / "stage4_cloud_iaas_stability.csv"
    stab_df = pd.read_csv(stab_p) if stab_p.exists() else None
    sc_p = r_dir / "stage4_scalability.csv"
    sc_df = pd.read_csv(sc_p) if sc_p.exists() else None
    miss_p = r_dir / "stage4_missingness.csv"
    miss_df = pd.read_csv(miss_p) if miss_p.exists() else None
    onl_p = r_dir / "stage4_online_stream.csv"
    onl_df = pd.read_csv(onl_p) if onl_p.exists() else None

    opt_checks = (
        ("stage4_scalability", sc_df),
        ("stage4_missingness", miss_df),
        ("stage4_online_stream", onl_df),
    )
    for name, df in (
        ("stage1", s1_df),
        ("stage1_abl", s1_abl),
        ("stage2", s2_df),
        ("stage3", s3_df),
        ("stage4_cal", cal_df),
        ("stage4_test", s4_df),
        ("para", para_df),
        ("drift", dr_df),
        *opt_checks,
    ):
        if df is not None and "is_synthetic_data" in df.columns and bool(df["is_synthetic_data"].any()):
            raise RuntimeError(f"{name} contains synthetic rows")

    test_seeds = sorted(int(s) for s in s4_df["pool_seed"].unique())
    core4 = _prepare_core4_frames(s1_df, s2_df, s3_df, s4_df, test_seeds=test_seeds)

    figs: List[Path] = []
    figs.extend(plot_paper_fig1a_progression_hit_rate(core4, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig1b_progression_regret(core4, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig2a_pareto_cost_accuracy(core4, s4_df, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig2b_pareto_latency_regret(core4, s4_df, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig3a_calibration_reliability(heldout_cal, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig3b_crc_cache_safety(locked, cal_df, s3_df, s4_df, test_seeds, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig4a_paraphrase_hit_rate(s4_df, para_df, f_dir, dpi=dpi))
    figs.extend(plot_paper_fig4b_paraphrase_savings(para_df, f_dir, dpi=dpi))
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
    parser.add_argument("--runs-dir", default="results/runs")
    parser.add_argument("--figures-dir", default="results/figures/stages")
    parser.add_argument("--tables-dir", default="results/tables/stages")
    parser.add_argument("--paper-figures-dir", default="results/figures/paper")
    parser.add_argument("--paper-tables-dir", default="results/tables/paper")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    figs, tables = build_stage_artifacts(
        runs_dir=args.runs_dir,
        figures_dir=args.figures_dir,
        tables_dir=args.tables_dir,
        dpi=args.dpi,
    )
    p_figs, p_tables = build_paper_artifacts(
        runs_dir=args.runs_dir,
        figures_dir=args.paper_figures_dir,
        tables_dir=args.paper_tables_dir,
        dpi=args.dpi,
    )
    print("Generated stage figures:", [str(p) for p in figs])
    print("Generated stage tables:", [str(p) for p in tables])
    print("Generated paper figures:", [str(p) for p in p_figs])
    print("Generated paper tables:", [str(p) for p in p_tables])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
