"""Export paper-ready CSV, LaTeX, and Markdown summary tables."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from cascade_qos.config import PricingConfig
from cascade_qos.eval.metrics import (
    aurc,
    bootstrap_ci,
    cost_save_at_matched_quality,
    dollar_cost_per_1k,
    expected_calibration_error,
    gap_at_oracle,
    latency_percentiles_by_pass,
    silent_mistake_rate,
    tier_traffic_split,
    top1_hit_rate,
    wilcoxon_p_value,
    write_back_poison_rate,
)
from cascade_qos.types import QWS_ATTRIBUTE_COLUMNS


def _check_synthetic(df: pd.DataFrame, allow_synthetic: bool) -> bool:
    has_synth = bool(df.get("is_synthetic_data", pd.Series(dtype=bool)).any())
    if has_synth and not allow_synthetic:
        raise RuntimeError(
            "Refusing to export tables from synthetic fallback data without allow_synthetic=True."
        )
    return has_synth


def build_stable_summary_table(
    stable_df: pd.DataFrame,
    allow_synthetic: bool = False,
    pricing: Optional[PricingConfig] = None,
    bootstrap_resamples: int = 1000,
    bootstrap_seed: int = 42,
) -> pd.DataFrame:
    _check_synthetic(stable_df, allow_synthetic)
    p_cfg = pricing or PricingConfig()
    cas_df = stable_df[stable_df["condition"] == "cascade"] if "condition" in stable_df.columns else pd.DataFrame()
    rows = []
    for (cond, tkind), grp in stable_df.groupby(["condition", "task_kind"]):
        reg_vals = grp["regret"].tolist()
        ci = bootstrap_ci(reg_vals, n_resamples=bootstrap_resamples, seed=bootstrap_seed)
        hit_vals = [1.0 if float(r) <= 1e-9 else 0.0 for r in reg_vals]
        hit_ci = bootstrap_ci(hit_vals, n_resamples=bootstrap_resamples, seed=bootstrap_seed)
        ndcg_mean = float(grp["ndcg_at_5"].mean()) if "ndcg_at_5" in grp.columns else float("nan")
        p_tok = grp["prompt_tokens"].astype(int).tolist() if "prompt_tokens" in grp.columns else [0] * len(grp)
        c_tok = grp["completion_tokens"].astype(int).tolist() if "completion_tokens" in grp.columns else [0] * len(grp)
        tiers = grp["tier"].astype(str).tolist() if "tier" in grp.columns else ["baseline"] * len(grp)
        cost_1k = dollar_cost_per_1k(
            p_tok,
            c_tok,
            tiers,
            input_per_1m_usd=p_cfg.default_input_per_1m_usd,
            output_per_1m_usd=p_cfg.default_output_per_1m_usd,
            tier1_per_1k_calls_usd=p_cfg.tier1_per_1k_calls_usd,
        )
        p_vs_cas = float("nan")
        if cond != "cascade" and len(cas_df) > 0:
            cas_sub = cas_df[cas_df["task_kind"] == tkind]
            merged = grp.merge(cas_sub, on=["task_key", "pool_seed", "pass_idx"], suffixes=("_other", "_cas"))
            if len(merged) >= 2:
                p_vs_cas = wilcoxon_p_value(merged["regret_cas"].tolist(), merged["regret_other"].tolist())
        rows.append({
            "condition": cond,
            "task_kind": tkind,
            "n": len(grp),
            "mean_regret": round(ci.mean, 4),
            "regret_ci_lower": round(ci.lower, 4),
            "regret_ci_upper": round(ci.upper, 4),
            "regret_95ci": str(ci),
            "top1_hit_rate": round(hit_ci.mean, 4),
            "hit_ci_lower": round(hit_ci.lower, 4),
            "hit_ci_upper": round(hit_ci.upper, 4),
            "ndcg_at_5": round(ndcg_mean, 4),
            "cost_per_1k_usd": round(cost_1k, 4),
            "wilcoxon_p_vs_cascade": round(p_vs_cas, 6) if not np.isnan(p_vs_cas) else float("nan"),
            "total_api_calls": int(grp["api_calls"].sum()) if "api_calls" in grp.columns else 0,
        })
    return pd.DataFrame(rows)


def build_cascade_split_table(
    stable_df: pd.DataFrame,
    allow_synthetic: bool = False,
    pricing: Optional[PricingConfig] = None,
) -> pd.DataFrame:
    _check_synthetic(stable_df, allow_synthetic)
    p_cfg = pricing or PricingConfig()
    cas = stable_df[stable_df["condition"] == "cascade"] if "condition" in stable_df.columns else stable_df
    if len(cas) == 0:
        return pd.DataFrame()
    lat_map = latency_percentiles_by_pass(cas["latency_seconds"].tolist(), cas["pass_kind"].tolist())
    rows = []
    for pk in ("cold", "warm"):
        sub = cas[cas["pass_kind"] == pk]
        if len(sub) == 0:
            continue
        sp = tier_traffic_split(sub["tier"].tolist())
        p50, p95 = lat_map.get(pk, (0.0, 0.0))
        p_tok = sub["prompt_tokens"].astype(int).tolist() if "prompt_tokens" in sub.columns else [0] * len(sub)
        c_tok = sub["completion_tokens"].astype(int).tolist() if "completion_tokens" in sub.columns else [0] * len(sub)
        cost_1k = dollar_cost_per_1k(
            p_tok,
            c_tok,
            sub["tier"].astype(str).tolist(),
            input_per_1m_usd=p_cfg.default_input_per_1m_usd,
            output_per_1m_usd=p_cfg.default_output_per_1m_usd,
            tier1_per_1k_calls_usd=p_cfg.tier1_per_1k_calls_usd,
        )
        confs = pd.to_numeric(sub["tier1_confidence"], errors="coerce").dropna().tolist() if "tier1_confidence" in sub.columns else []
        ece_val = expected_calibration_error(confs, sub.loc[sub["tier1_confidence"].notna(), "regret"].tolist())[0] if confs else float("nan")
        rows.append({
            "pass_kind": pk,
            "n": len(sub),
            "index_pct": round(sp["index"], 1),
            "laya_pct": round(sp["laya"], 1),
            "llm_pct": round(sp["llm"], 1),
            "mean_regret": round(float(sub["regret"].mean()), 4),
            "top1_hit_rate": round(top1_hit_rate(sub["regret"].tolist()), 4),
            "silent_mistake_rate": round(silent_mistake_rate(sub["tier"].tolist(), sub["regret"].tolist()), 4),
            "write_back_poison_rate": round(write_back_poison_rate(sub["tier"].tolist(), sub["regret"].tolist()), 4),
            "ece": round(ece_val, 4) if not np.isnan(ece_val) else float("nan"),
            "p50_latency_s": round(p50, 4),
            "p95_latency_s": round(p95, 4),
            "mean_routing_overhead_s": round(float(sub["routing_overhead_seconds"].mean()), 6) if "routing_overhead_seconds" in sub.columns else 0.0,
            "cost_per_1k_usd": round(cost_1k, 4),
            "llm_calls": int(sub["api_calls"].sum()),
        })
    return pd.DataFrame(rows)


def build_per_task_table(stable_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (tkey, tkind, cond), grp in stable_df.groupby(["task_key", "task_kind", "condition"]):
        rows.append({
            "task_key": tkey,
            "task_kind": tkind,
            "condition": cond,
            "n": len(grp),
            "mean_regret": round(float(grp["regret"].mean()), 4),
            "top1_hit_rate": round(top1_hit_rate(grp["regret"].tolist()), 4),
            "ndcg_at_5": round(float(grp["ndcg_at_5"].mean()), 4) if "ndcg_at_5" in grp.columns else float("nan"),
            "weight_cosine_sim": round(float(grp["weight_cosine_sim"].mean()), 4) if "weight_cosine_sim" in grp.columns else float("nan"),
        })
    return pd.DataFrame(rows)


def build_per_attribute_table(stable_df: pd.DataFrame) -> pd.DataFrame:
    if "weight_mae_json" not in stable_df.columns:
        return pd.DataFrame()
    rows = []
    for cond, grp in stable_df.groupby("condition"):
        mae_lists: Dict[str, List[float]] = {c: [] for c in QWS_ATTRIBUTE_COLUMNS}
        qos_lists: Dict[str, List[float]] = {c: [] for c in QWS_ATTRIBUTE_COLUMNS}
        for raw_m in grp["weight_mae_json"].dropna():
            d = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
            for c in QWS_ATTRIBUTE_COLUMNS:
                if c in d:
                    mae_lists[c].append(float(d[c]))
        if "achieved_qos_json" in grp.columns:
            for raw_q in grp["achieved_qos_json"].dropna():
                q = json.loads(raw_q) if isinstance(raw_q, str) else raw_q
                for c in QWS_ATTRIBUTE_COLUMNS:
                    if c in q:
                        qos_lists[c].append(float(q[c]))
        for c in QWS_ATTRIBUTE_COLUMNS:
            rows.append({
                "condition": cond,
                "attribute": c,
                "weight_mae": round(float(np.mean(mae_lists[c])), 4) if mae_lists[c] else float("nan"),
                "achieved_qos": round(float(np.mean(qos_lists[c])), 4) if qos_lists[c] else float("nan"),
            })
    return pd.DataFrame(rows)


def build_failure_modes_table(stable_df: pd.DataFrame) -> pd.DataFrame:
    if "failure_mode" not in stable_df.columns:
        return pd.DataFrame()
    sub = stable_df[stable_df["failure_mode"] != "none"]
    if len(sub) == 0:
        return pd.DataFrame(columns=["condition", "failure_mode", "count", "share_pct"])
    rows = []
    for cond, grp in sub.groupby("condition"):
        tot = len(grp)
        for mode, mgrp in grp.groupby("failure_mode"):
            rows.append({
                "condition": cond,
                "failure_mode": mode,
                "count": len(mgrp),
                "share_pct": round(len(mgrp) * 100.0 / tot, 2),
            })
    return pd.DataFrame(rows)


def build_drift_summary_table(drift_df: pd.DataFrame, allow_synthetic: bool = False) -> pd.DataFrame:
    """Summarize adaptation lag (with censoring) and cumulative drift regret by profile & condition."""
    _check_synthetic(drift_df, allow_synthetic)
    rows = []
    for (prof, cond), sub in drift_df.groupby(["profile", "condition"]):
        censored = sub["censored"].astype(bool)
        obs_lag = pd.to_numeric(sub.loc[~censored, "lag_rounds"], errors="coerce").dropna()
        rows.append({
            "profile": prof,
            "condition": cond,
            "n_trials": len(sub),
            "n_censored": int(censored.sum()),
            "mean_lag_rounds": round(float(obs_lag.mean()), 3) if len(obs_lag) else float("nan"),
            "mean_cumulative_drift_regret": round(float(sub["cumulative_drift_regret"].mean()), 4),
        })
    return pd.DataFrame(rows)


def export_table(df: pd.DataFrame, stem_path: Path) -> List[Path]:
    """Write DataFrame to a single .csv file."""
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    csv_p = stem_path.with_suffix(".csv")
    df.to_csv(csv_p, index=False)
    return [csv_p]


def build_all_tables(
    runs_dir: Path,
    tables_dir: Path,
    allow_synthetic: bool = False,
    pricing: Optional[PricingConfig] = None,
) -> Dict[str, List[Path]]:
    outputs: Dict[str, List[Path]] = {}
    stable_files = sorted(runs_dir.glob("*stable*.csv"))
    if stable_files:
        st_df = pd.concat([pd.read_csv(f) for f in stable_files], ignore_index=True)
        key_cols = [c for c in ("task_key", "pool_seed", "condition", "pass_idx") if c in st_df.columns]
        if key_cols:
            st_df = st_df.drop_duplicates(subset=key_cols, keep="last")
        if {"task_key", "pool_seed", "pass_idx", "condition"}.issubset(st_df.columns):
            conds = st_df["condition"].unique().tolist()
            if len(conds) > 1:
                common_keys = None
                for c in conds:
                    c_keys = set(
                        st_df.loc[st_df["condition"] == c, ["task_key", "pool_seed", "pass_idx"]]
                        .itertuples(index=False, name=None)
                    )
                    common_keys = c_keys if common_keys is None else (common_keys & c_keys)
                if common_keys:
                    mask = st_df[["task_key", "pool_seed", "pass_idx"]].apply(tuple, axis=1).isin(common_keys)
                    st_df = st_df[mask].reset_index(drop=True)
        if len(st_df) > 0:
            outputs["stable_summary"] = export_table(
                build_stable_summary_table(st_df, allow_synthetic=allow_synthetic, pricing=pricing),
                tables_dir / "stable_summary",
            )
            split_df = build_cascade_split_table(st_df, allow_synthetic=allow_synthetic, pricing=pricing)
            if len(split_df) > 0:
                outputs["cascade_split"] = export_table(split_df, tables_dir / "cascade_split")
            pt_df = build_per_task_table(st_df)
            if len(pt_df) > 0:
                outputs["per_task_summary"] = export_table(pt_df, tables_dir / "per_task_summary")
            pa_df = build_per_attribute_table(st_df)
            if len(pa_df) > 0:
                outputs["per_attribute_summary"] = export_table(pa_df, tables_dir / "per_attribute_summary")
            fm_df = build_failure_modes_table(st_df)
            if len(fm_df) > 0:
                outputs["failure_modes"] = export_table(fm_df, tables_dir / "failure_modes")

    cq_path = tables_dir / "cost_quality_curve.csv"
    if cq_path.exists():
        cq_df = pd.read_csv(cq_path)
        if len(cq_df) > 0 and {"escalation_rate", "cascade_mean_regret"}.issubset(cq_df.columns):
            p_cfg = pricing or PricingConfig()
            t1_cost_1k = p_cfg.tier1_per_1k_calls_usd
            t2_cost_1k = (
                (1000.0 * p_cfg.default_input_per_1m_usd + 150.0 * p_cfg.default_output_per_1m_usd)
                / 1000.0
            )
            rows_cq = list(zip(cq_df["threshold"], cq_df["escalation_rate"], cq_df["cascade_mean_regret"]))
            ref_reg = float(cq_df["cascade_mean_regret"].iloc[-1])
            routing_df = pd.DataFrame([{
                "aurc": round(aurc(cq_df["escalation_rate"].tolist(), cq_df["cascade_mean_regret"].tolist()), 6),
                "tier1_cost_per_1k_usd": round(t1_cost_1k, 4),
                "tier2_cost_per_1k_usd": round(t2_cost_1k, 4),
                "cost_save_at_matched_quality_pct": round(
                    cost_save_at_matched_quality(rows_cq, ref_reg, tier1_cost_per_1k=t1_cost_1k, tier2_cost_per_1k=t2_cost_1k),
                    2,
                ),
                "gap_at_oracle": round(gap_at_oracle(float(cq_df["cascade_mean_regret"].min())), 6),
            }])
            outputs["routing_summary"] = export_table(routing_df, tables_dir / "routing_summary")

    drift_files = sorted(runs_dir.glob("*drift*.csv"))
    if drift_files:
        dr_df = pd.concat([pd.read_csv(f) for f in drift_files], ignore_index=True)
        if len(dr_df) > 0:
            outputs["drift_summary"] = export_table(
                build_drift_summary_table(dr_df, allow_synthetic=allow_synthetic),
                tables_dir / "drift_summary",
            )
    return outputs
