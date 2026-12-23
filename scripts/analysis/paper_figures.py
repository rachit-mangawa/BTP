from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analysis.stage_plots import (
    CORE4_COLORS,
    CORE4_LABELS,
    CORE4_MARKERS,
    CORE4_ORDER,
    INK,
    PALETTE,
    _apply_paper_style,
    _panel_tag,
    _save_fig,
    _style_ax,
)
from scripts.eval.metrics import bootstrap_ci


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
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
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

    ax.scatter(t2_cost, t2_hard, color=PALETTE["crimson"], marker="D", s=44, edgecolors=INK, linewidths=0.6, label="Pure Tier 2 LLM", zorder=4)
    ax.plot([t2_cost, t2_cost], [ylim[0], t2_hard], linestyle=":", color=PALETTE["crimson"], lw=0.75, alpha=0.75, zorder=2)
    ax.plot([xlim[0], t2_cost], [t2_hard, t2_hard], linestyle=":", color=PALETTE["crimson"], lw=0.75, alpha=0.75, zorder=2)
    x_items.append((t2_cost, f"${t2_cost:.3f}", PALETTE["crimson"], False))
    y_items.append((t2_hard, f"{t2_hard:.1f}%", PALETTE["crimson"], False))

    ours_c, _, _, _ = pts["mixed_llm_reasoner"]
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
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=6.6)
    return _save_fig(fig, out_dir / "fig2a_pareto_cost_accuracy", dpi=dpi)


def plot_paper_fig2b_pareto_latency_regret(
    core4: Dict[str, pd.DataFrame],
    s4_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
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

    ax.scatter(t2_lat, t2_reg, color=PALETTE["crimson"], marker="D", s=44, edgecolors=INK, linewidths=0.6, label="Pure Tier 2 LLM", zorder=4)
    ax.plot([t2_lat, t2_lat], [ylim[0], t2_reg], linestyle=":", color=PALETTE["crimson"], lw=0.75, alpha=0.75, zorder=2)
    ax.plot([xlim[0], t2_lat], [t2_reg, t2_reg], linestyle=":", color=PALETTE["crimson"], lw=0.75, alpha=0.75, zorder=2)
    x_items.append((t2_lat, f"{t2_lat:.0f}", PALETTE["crimson"], False))
    y_items.append((t2_reg, f"{t2_reg:.4f}", PALETTE["crimson"], False))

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
    ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=6.6)
    return _save_fig(fig, out_dir / "fig2b_pareto_latency_regret", dpi=dpi)


def plot_paper_fig3a_calibration_reliability(
    heldout_cal: Dict[str, object],
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, ax = plt.subplots(figsize=(3.45, 2.6), layout="constrained")

    ax.plot([0, 1], [0, 1], linestyle="--", color=PALETTE["grey"], lw=1.0, label="Ideal (y=x)", zorder=2)
    pre_bins = heldout_cal.get("pre_bins", [])
    post_bins = heldout_cal.get("post_bins", [])
    if pre_bins:
        ax.plot(
            [b["pred_acc"] for b in pre_bins],
            [b["emp_acc"] for b in pre_bins],
            marker="s",
            color=PALETTE["rust"],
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
            color=PALETTE["ours_navy"],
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
    colors = [PALETTE["rust"], PALETTE["cobalt"], PALETTE["slate"], PALETTE["ours_navy"]]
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
    cols = {"cascade_full_t0_t1_t2": PALETTE["ours_navy"], "exact_hash_t0_t1_t2": PALETTE["grey"]}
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
    ax.bar(metrics_x - 0.17, cas_norm, 0.32, color=PALETTE["ours_navy"], edgecolor=INK, linewidth=0.5, label="Mixed + LLM (Ours)", zorder=3)
    ax.bar(metrics_x + 0.17, ex_norm, 0.32, color=PALETTE["grey"], edgecolor=INK, linewidth=0.5, label="Exact-Hash T0 Ablation", zorder=3)

    ax.text(0 - 0.17, cas_norm[0] + 2.5, f"{cas_lat:.1f} ms\n(-{(1 - cas_lat/ex_lat)*100:.1f}%)", ha="center", va="bottom", fontsize=6.8, color=PALETTE["ours_navy"], fontweight="bold")
    ax.text(0 + 0.17, 102.5, f"{ex_lat:.1f} ms", ha="center", va="bottom", fontsize=6.8)
    ax.text(1 - 0.17, cas_norm[1] + 2.5, f"${cas_cost:.4f}\n(-{(1 - cas_cost/ex_cost)*100:.1f}%)", ha="center", va="bottom", fontsize=6.8, color=PALETTE["ours_navy"], fontweight="bold")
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
        "global_fixed": PALETTE["rust"],
        "naive_service_id_cache": PALETTE["grey"],
        "cascade": PALETTE["ours_navy"],
        "lookup_table": PALETTE["ours_teal"],
    }
    finals: Dict[str, float] = {}
    n_slices = 20
    for cond in conds:
        sub = dr_df[dr_df["condition"] == cond]
        if sub.empty:
            continue
        traces = np.vstack([np.cumsum(json.loads(s)) for s in sub["round_regrets_json"]])
        mean_cum = traces.mean(axis=0)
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
            color=PALETTE["ours_navy"],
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
            color=PALETTE["rust"],
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": PALETTE["rust"], "lw": 0.6},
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


def plot_paper_fig6_scalability(
    sc_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    cond_meta = (
        ("cascade", "Cascade (T0+T1+T2)", PALETTE["ours_navy"], "*"),
        ("mcdm_only", "MCDM Only (Ref.)", PALETTE["ours_teal"], "s"),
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
    return _save_fig(fig, out_dir / "fig6_scalability", dpi=dpi)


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
    cols = [PALETTE["ours_navy"] if t == "clean" else (PALETTE["ours_teal"] if t == "mcar" else PALETTE["crimson"]) for _, _, t in slices]
    vals = [v for _, v, _ in slices]
    bars = ax.bar(x, vals, width=0.55, color=cols, edgecolor=INK, linewidth=0.5, zorder=3)
    ax.bar_label(bars, fmt="%.4f", fontsize=7.0, padding=2)
    ax.set_xticks(x, [lbl for lbl, _, _ in slices], fontsize=7.2)
    ax.set_ylabel("Mean Regret")
    ax.set_xlabel("Missingness Regime")
    ax.set_ylim(0, max(vals) * 1.28 if vals and max(vals) > 0 else 0.05)
    _style_ax(ax)
    return _save_fig(fig, out_dir / "fig7_missingness", dpi=dpi)


def plot_paper_fig8_online_stream(
    onl_df: pd.DataFrame,
    out_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    _apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.65), layout="constrained")
    x = onl_df["request_idx"].to_numpy(dtype=float)
    if "rolling_t0_pct" in onl_df.columns:
        ax1.plot(x, onl_df["rolling_t0_pct"], color=PALETTE["ours_navy"], lw=1.6, label="Tier 0 (%)")
    if "rolling_t1_pct" in onl_df.columns:
        ax1.plot(x, onl_df["rolling_t1_pct"], color=PALETTE["ours_teal"], lw=1.6, label="Tier 1 (%)")
    if "rolling_t2_pct" in onl_df.columns:
        ax1.plot(x, onl_df["rolling_t2_pct"], color=PALETTE["crimson"], lw=1.6, label="Tier 2 (%)")
    ax1.set_xlabel("Stream Request Index")
    ax1.set_ylabel("Rolling Tier Share (%)")
    ax1.set_ylim(-3, 105)
    ax1.legend(loc="best", fontsize=6.8)
    _style_ax(ax1)
    _panel_tag(ax1, "A")

    if "cumulative_cost_savings_pct" in onl_df.columns:
        ax2.plot(x, onl_df["cumulative_cost_savings_pct"], color=PALETTE["ours_navy"], lw=1.8, label="Cumulative Savings (%)")
    ax2.set_xlabel("Stream Request Index")
    ax2.set_ylabel("Cost Savings vs T2 (%)")
    _style_ax(ax2)
    _panel_tag(ax2, "B")
    return _save_fig(fig, out_dir / "fig8_online_stream", dpi=dpi)
