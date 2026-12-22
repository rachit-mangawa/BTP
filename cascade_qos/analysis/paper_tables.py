from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cascade_qos.analysis.stage_plots import CORE4_LABELS, CORE4_ORDER
from cascade_qos.eval.metrics import bootstrap_ci, build_no_query_untouched_table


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
