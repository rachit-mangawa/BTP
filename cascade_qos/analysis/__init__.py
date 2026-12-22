"""Publication-ready tables and figures for 3-tier cascade evaluation."""
from __future__ import annotations

from cascade_qos.analysis.figures import (
    apply_publication_style,
    build_all_figures,
    plot_fig01_qos_radar,
    plot_fig02_tier_traffic_donut,
    plot_fig03_method_comparison_bar,
    plot_fig04_per_task_accuracy_bar,
    plot_fig05_latency_comparison_bar,
    plot_fig06_latency_histogram,
    plot_fig07_confidence_histogram,
    plot_fig08_cost_quality_curve,
    plot_fig09_drift_time_series,
    plot_fig10_online_warmup_stream,
    plot_fig11_heatmaps,
    plot_fig12_scalability_robustness,
)
from cascade_qos.analysis.tables import (
    build_all_tables,
    build_cascade_split_table,
    build_drift_summary_table,
    build_failure_modes_table,
    build_per_attribute_table,
    build_per_task_table,
    build_stable_summary_table,
    export_table,
)

__all__ = [
    "apply_publication_style",
    "plot_fig01_qos_radar",
    "plot_fig02_tier_traffic_donut",
    "plot_fig03_method_comparison_bar",
    "plot_fig04_per_task_accuracy_bar",
    "plot_fig05_latency_comparison_bar",
    "plot_fig06_latency_histogram",
    "plot_fig07_confidence_histogram",
    "plot_fig08_cost_quality_curve",
    "plot_fig09_drift_time_series",
    "plot_fig10_online_warmup_stream",
    "plot_fig11_heatmaps",
    "plot_fig12_scalability_robustness",
    "build_all_figures",
    "build_stable_summary_table",
    "build_cascade_split_table",
    "build_drift_summary_table",
    "build_per_task_table",
    "build_per_attribute_table",
    "build_failure_modes_table",
    "export_table",
    "build_all_tables",
]
