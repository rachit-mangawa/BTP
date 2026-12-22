# Graph Report - research-grade-cascade-qos  (2026-12-22)

## Corpus Check
- 49 files · ~72,304 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 894 nodes · 2191 edges · 49 communities (44 shown, 5 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 233 edges (avg confidence: 0.91)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- drift_eval.py
- reasoners.py
- config.yaml
- config.py
- paper_figures.py
- weighted_sum.py
- tier1_gemini_decision.py
- run_sweep.py
- figures.py
- tables.py
- config.yaml
- test_tiers.py
- _stage4_common.py
- run_stage4_stress.py
- metrics.py
- tier1_local_embed.py
- tasks.py
- wsdream.py
- qws.py
- test_data.py
- config.yaml
- tier0_index.py
- drift.py
- config.yaml
- metrics.py
- cloud_iaas.py
- metrics.py
- metrics.py
- storage.py
- config.yaml
- config.yaml
- prepare_data.py
- config.yaml
- config.yaml
- preprocessing.py
- config.yaml
- config.yaml
- config.yaml
- config.yaml
- metrics.py
- config.yaml
- run_stage4_tuning.py
- metrics.py
- metrics.py
- config.yaml
- test_smoke.py
- _dry_run.py
- pyproject.toml

## God Nodes (most connected - your core abstractions)
1. `CandidatePool` - 43 edges
2. `CascadeController` - 40 edges
3. `SemanticIndex` - 36 edges
4. `load_config()` - 28 edges
5. `main()` - 23 edges
6. `_save_fig()` - 23 edges
7. `SentenceTransformerEmbedder` - 23 edges
8. `main()` - 20 edges
9. `main()` - 19 edges
10. `LLMBackend` - 18 edges

## Surprising Connections (you probably didn't know these)
- `main()` --uses--> `CandidatePool`  [INFERRED]
  experiments/run_stage2_decision_only.py → src/cascade_qos/types.py
- `main()` --uses--> `CandidatePool`  [INFERRED]
  experiments/run_stage3_indexer_decision.py → src/cascade_qos/types.py
- `test_metrics_edge_cases()` --uses--> `CandidatePool`  [INFERRED]
  tests/test_eval.py → src/cascade_qos/types.py
- `main()` --uses--> `RateLimiter`  [INFERRED]
  experiments/run_stage2_decision_only.py → src/cascade_qos/tiers/rate_limit.py
- `main()` --uses--> `RateLimiter`  [INFERRED]
  experiments/run_stage3_indexer_decision.py → src/cascade_qos/tiers/rate_limit.py

## Import Cycles
- None detected.

## Communities (49 total, 5 thin omitted)

### Community 0 - "drift_eval.py"
Cohesion: 0.05
Nodes (38): main(), main(), main(), main(), main(), _mean_pairwise_l1(), _select_stability_tasks(), run_drift_protocol() (+30 more)

### Community 1 - "reasoners.py"
Cohesion: 0.06
Nodes (30): format_digest(), make_record(), MemoryRecord, MemoryStore, new_record_id(), _outlier_row_fraction(), summarize_pool(), AgentController (+22 more)

### Community 2 - "config.yaml"
Cohesion: 0.08
Nodes (63): description, weights, description, weights, qos_archetypes, cloud_iaas, balanced_general, compute_heavy (+55 more)

### Community 3 - "config.py"
Cohesion: 0.07
Nodes (30): AgentConfig, AppConfig, CascadeConfig, CloudIaasConfig, DriftConfig, EvalConfig, FiguresConfig, _filter_fields() (+22 more)

### Community 4 - "paper_figures.py"
Cohesion: 0.17
Nodes (36): apply_publication_style(), _pareto_points(), _place_margin_labels(), plot_paper_fig1a_progression_hit_rate(), plot_paper_fig1b_progression_regret(), plot_paper_fig2a_pareto_cost_accuracy(), plot_paper_fig2b_pareto_latency_regret(), plot_paper_fig3a_calibration_reliability() (+28 more)

### Community 5 - "weighted_sum.py"
Cohesion: 0.13
Nodes (17): best_per_pool_oracle_utility(), score_pool(), skyline(), _skyline_numba(), skyline_then_topsis(), rank_topsis(), topsis(), rank_weighted_sum() (+9 more)

### Community 6 - "tier1_gemini_decision.py"
Cohesion: 0.10
Nodes (12): DryRunSweepSystem1, DryRunSystem1, _build_score_criteria(), GeminiDecisionModel, _get_field(), _normalize_weights(), LayaDecisionModel, _l2_normalize() (+4 more)

### Community 7 - "run_sweep.py"
Cohesion: 0.13
Nodes (5): _extract_status_code(), is_rate_limit_or_transient_error(), IndexHit, build_system1_from_config(), System1Model

### Community 8 - "figures.py"
Cohesion: 0.32
Nodes (19): main(), build_all_figures(), format_latency(), format_regret(), plot_fig01_qos_radar(), plot_fig02_tier_traffic_donut(), plot_fig03_method_comparison_bar(), plot_fig04_per_task_accuracy_bar() (+11 more)

### Community 9 - "tables.py"
Cohesion: 0.17
Nodes (20): build_all_tables(), build_cascade_split_table(), build_drift_summary_table(), build_failure_modes_table(), build_per_attribute_table(), build_per_task_table(), build_stable_summary_table(), _check_synthetic() (+12 more)

### Community 10 - "config.yaml"
Cohesion: 0.09
Nodes (23): input_per_1m_usd, output_per_1m_usd, input_per_1m_usd, output_per_1m_usd, gemini-2.5-flash, gemini-4-hydrogen, nvidia/nemotron-3.5-bolt-e4b, nvidia/nemotron-3-ultra-550b-a55b (+15 more)

### Community 11 - "test_tiers.py"
Cohesion: 0.10
Nodes (7): ExactHashIndex, test_direct_weight_reasoner_cloud_iaas_anchors_and_strict_json(), test_exact_hash_index_normalization(), test_gemini_decision_choice_mode_mixture_and_validation(), test_gemini_decision_model_payload_normalization_and_retry(), test_laya_model_confidence_and_predict(), test_local_embedding_tier1()

### Community 12 - "_stage4_common.py"
Cohesion: 0.24
Nodes (17): main(), build_sweep_rows(), build_t1_cloud_model(), calibration_bins(), compute_family_clustered_significance(), evaluate_model_pair(), _operator_u(), _oracle_u() (+9 more)

### Community 13 - "run_stage4_stress.py"
Cohesion: 0.20
Nodes (13): _load_locked_thresholds(), main(), run_stage4_missingness(), run_stage4_online_stream(), run_stage4_scalability(), main(), _eval_train_cv_point(), _task_queries() (+5 more)

### Community 14 - "metrics.py"
Cohesion: 0.15
Nodes (14): adaptation_lag(), AdaptationLagResult, cost_quality_curve(), cumulative_drift_regret(), DecisionCostSummary, fallback_trigger_rate(), latency_percentiles(), latency_percentiles_by_pass() (+6 more)

### Community 15 - "tier1_local_embed.py"
Cohesion: 0.20
Nodes (7): _kendall_tau_top_k(), main(), _get_embedder(), SentenceTransformerEmbedder, _align_weights(), _l2_normalize(), LocalEmbeddingTier1

### Community 16 - "tasks.py"
Cohesion: 0.22
Nodes (12): all_task_keys(), _build_cloud_iaas_splits(), CloudIaaSTask, get_cloud_iaas_lookup_weights(), get_lookup_weights(), get_wsdream_lookup_weights(), _lookup_from_table(), nearest_profile_key() (+4 more)

### Community 17 - "wsdream.py"
Cohesion: 0.15
Nodes (9): aggregate_wsdream2_file(), download_wsdream_dataset1(), download_wsdream_dataset2(), load_wsdream_dataset1(), load_wsdream_dataset2_aggregated(), load_wsdream_dataset2_long(), _read_matrix(), wsdream1_to_candidate_pool() (+1 more)

### Community 18 - "qws.py"
Cohesion: 0.17
Nodes (8): normalize_benefit_oriented(), generate_synthetic_qws(), load_qws_normalized(), _sample_bounded(), synthetic_qws_normalized(), synthetic_qws_raw(), test_load_qws_normalized_synthetic_fallback(), test_normalization_cost_inversion_and_zero_variance()

### Community 19 - "test_data.py"
Cohesion: 0.15
Nodes (9): load_qws(), parse_qws_text(), attribute_failure_mode(), test_cloud_iaas_tasks_and_lookup_fallback(), test_load_default_config(), test_parse_qws_embedded_comma_and_comments(), test_parse_qws_malformed_row_and_non_numeric_raises(), test_real_qws_row_count() (+1 more)

### Community 20 - "config.yaml"
Cohesion: 0.14
Nodes (14): cascade, confidence_agg, confidence_threshold, embedder_model, gemini_decision_api_key_env, gemini_decision_api_version, gemini_decision_mode, gemini_decision_model (+6 more)

### Community 21 - "tier0_index.py"
Cohesion: 0.23
Nodes (4): _idx_factory(), SemanticIndex, test_semantic_index_size_and_eviction(), test_semantic_index_threshold_and_shape_safety()

### Community 22 - "drift.py"
Cohesion: 0.18
Nodes (6): _degradation_curve(), DriftSequence, find_common_top_choice(), make_drift_alert_fn(), simulate_drift_sequence(), wsdream2_to_drift_sequence()

### Community 23 - "config.yaml"
Cohesion: 0.17
Nodes (11): agent, k_memory, tool_menu, figures, dpi, formats, show_titles, scalability (+3 more)

### Community 24 - "metrics.py"
Cohesion: 0.29
Nodes (9): main(), main(), sample_cloud_iaas_pool(), ndcg_at_k(), regret(), weight_cosine_similarity(), weight_mae(), CachedTier1Response (+1 more)

### Community 25 - "cloud_iaas.py"
Cohesion: 0.36
Nodes (10): build_cloud_iaas_catalog(), download_cloud_iaas(), _download_file(), _expand_vantage_items(), _fetch_azure_retail_fallback(), load_cloud_iaas(), load_cloud_iaas_normalized(), _parse_float() (+2 more)

### Community 26 - "metrics.py"
Cohesion: 0.20
Nodes (8): binary_expected_calibration_error(), brier_score(), crc_threshold_raw(), holm_bonferroni(), test_crc_raw_scores_alpha_005_feasible(), test_crc_threshold_raw_edge_cases(), test_expected_calibration_error_and_brier_score(), test_holm_bonferroni_monotonic()

### Community 27 - "metrics.py"
Cohesion: 0.18
Nodes (8): build_no_query_untouched_table(), dollar_cost_per_1k(), escalation_rate(), _is_valid_weights_json(), latency_p50_p95_p99(), summarize_token_latency_cost(), test_build_no_query_untouched_table_and_export(), test_token_latency_summary_and_pricing()

### Community 29 - "config.yaml"
Cohesion: 0.20
Nodes (10): drift, degradation_magnitude, degradation_profile, degradation_profiles, degrade_start_round, drift_rounds, n_trials, pool_size (+2 more)

### Community 30 - "config.yaml"
Cohesion: 0.20
Nodes (10): eval, bootstrap_resamples, bootstrap_seed, include_paraphrased_warm, n_passes, n_pools, paraphrases_per_task, pool_size (+2 more)

### Community 31 - "prepare_data.py"
Cohesion: 0.42
Nodes (7): main(), _missing_pct(), _prepare_cloud_iaas(), _prepare_qws(), _prepare_wsdream2(), _sha256_file(), download_qws()

### Community 32 - "config.yaml"
Cohesion: 0.25
Nodes (8): llm, api_key_env, base_url, max_tokens, model, provider, temperature, timeout_s

### Community 33 - "config.yaml"
Cohesion: 0.25
Nodes (8): paths, cloud_iaas_memory_path, data_dir, figures_dir, memory_path, runs_dir, tables_dir, wsdream_memory_path

### Community 34 - "preprocessing.py"
Cohesion: 0.29
Nodes (4): impute_missing(), inject_missingness(), sample_candidate_pool(), test_imputation_missingness_and_sampling()

### Community 35 - "config.yaml"
Cohesion: 0.33
Nodes (6): missingness, fractions, imputation_strategy, n_pools, pool_size, seed

### Community 36 - "config.yaml"
Cohesion: 0.33
Nodes (6): rate_limit, backoff_base_s, backoff_max_s, max_retries, tier1_min_interval_s, tier2_min_interval_s

### Community 37 - "config.yaml"
Cohesion: 0.33
Nodes (6): stability, n_tasks, pool_size, seed, stability_repeats, stability_temperatures

### Community 38 - "config.yaml"
Cohesion: 0.33
Nodes (6): threshold_grid, confidence_thresholds, n_pools, pool_size, seed, similarity_thresholds

### Community 39 - "metrics.py"
Cohesion: 0.33
Nodes (4): cliffs_delta(), MedianCI, paired_median_diff_ci(), test_cliffs_delta_and_paired_median_ci()

### Community 40 - "config.yaml"
Cohesion: 0.40
Nodes (5): wsdream, min_observations, n_pools, pool_size, seed

### Community 42 - "metrics.py"
Cohesion: 0.40
Nodes (3): composite_regret_profiles(), compute_regret_vector(), test_compute_regret_vector_and_composite_profiles()

### Community 43 - "metrics.py"
Cohesion: 0.40
Nodes (3): _hv_2d(), pareto_hypervolume(), test_pareto_hypervolume_uses_locked_nadir()

### Community 44 - "config.yaml"
Cohesion: 0.50
Nodes (4): online_stream, n_requests, rolling_window, seed

### Community 46 - "test_smoke.py"
Cohesion: 0.83
Nodes (3): _run_exp(), test_experiments_dry_run_smoke(), test_stage4_uses_cascade_controller_and_drift_reproducible()

## Knowledge Gaps
- **1 isolated node(s):** `cascade-qos`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 301 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CandidatePool` connect `weighted_sum.py` to `reasoners.py`, `config.py`, `run_sweep.py`, `metrics.py`, `drift.py`, `metrics.py`, `cloud_iaas.py`?**
  _High betweenness centrality (0.062) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `CandidatePool` (e.g. with `main()` and `main()`) actually correct?**
  _`CandidatePool` has 20 INFERRED edges - model-reasoned connections that need verification._
- **What connects `cascade-qos` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `drift_eval.py` be split into smaller, more focused modules?**
  _Cohesion score 0.051582278481012656 - nodes in this community are weakly interconnected._
- **Why does `CascadeController` connect `drift_eval.py` to `run_sweep.py`, `_stage4_common.py`, `run_stage4_stress.py`, `test_smoke.py`, `tier0_index.py`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 25 inferred relationships involving `CascadeController` (e.g. with `main()` and `main()`) actually correct?**
  _`CascadeController` has 25 INFERRED edges - model-reasoned connections that need verification._
- **Should `reasoners.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06185919343814081 - nodes in this community are weakly interconnected._