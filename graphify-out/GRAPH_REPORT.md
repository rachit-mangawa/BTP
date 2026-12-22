# Graph Report - research-grade-cascade-qos  (2026-12-22)

## Corpus Check
- 89 files · ~70,325 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 890 nodes · 2782 edges · 38 communities (33 shown, 5 thin omitted)
- Extraction: 84% EXTRACTED · 16% INFERRED · 0% AMBIGUOUS · INFERRED: 436 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- metrics.py
- reasoners.py
- config.py
- config.yaml
- drift.py
- stage_figures.py
- tier1_laya.py
- test_tiers.py
- _dry_run.py
- run_stage4_stress.py
- skyline.py
- wsdream.py
- qws.py
- stress.py
- tier1_supervised.py
- config.yaml
- cascade.py
- stable.py
- run_stage4_cascade_test.py
- config.yaml
- tasks.py
- config.yaml
- config.yaml
- config.yaml
- prepare_data.py
- config.yaml
- config.yaml
- config.yaml
- config.yaml
- config.yaml
- config.yaml
- tier0_index.py
- config.yaml
- run_stage4_tuning.py
- config.yaml
- test_smoke.py
- pyproject.toml

## God Nodes (most connected - your core abstractions)
1. `CandidatePool` - 95 edges
2. `CascadeController` - 44 edges
3. `load_config()` - 42 edges
4. `main()` - 41 edges
5. `AgentController` - 41 edges
6. `main()` - 36 edges
7. `SemanticIndex` - 36 edges
8. `test_expanded_metrics_and_all_figures()` - 32 edges
9. `score_pool()` - 28 edges
10. `sample_candidate_pool()` - 26 edges

## Surprising Connections (you probably didn't know these)
- `sample_pool()` --uses--> `CandidatePool`  [INFERRED]
  tests/test_stress_and_drift.py → src/cascade_qos/types.py
- `DryRunSystem1` --uses--> `System1Proposal`  [INFERRED]
  experiments/_dry_run.py → src/cascade_qos/types.py
- `main()` --calls--> `run_stable_protocol()`  [INFERRED]
  experiments/legacy/run_stable.py → src/cascade_qos/eval/stable.py
- `main()` --uses--> `CsvStorage`  [INFERRED]
  experiments/legacy/run_stable.py → src/cascade_qos/eval/storage.py
- `main()` --calls--> `build_backend_from_config()`  [INFERRED]
  experiments/legacy/run_stable.py → src/cascade_qos/tiers/backends.py

## Import Cycles
- None detected.

## Communities (38 total, 5 thin omitted)

### Community 0 - "metrics.py"
Cohesion: 0.05
Nodes (76): main(), main(), main(), _summarize_df_metrics(), build_all_figures(), format_latency(), format_regret(), plot_fig01_qos_radar() (+68 more)

### Community 1 - "reasoners.py"
Cohesion: 0.07
Nodes (29): format_digest(), make_record(), MemoryRecord, MemoryStore, new_record_id(), _outlier_row_fraction(), summarize_pool(), build_prompt() (+21 more)

### Community 2 - "config.py"
Cohesion: 0.05
Nodes (39): main(), _mean_pairwise_l1(), _select_stability_tasks(), AgentConfig, CascadeConfig, CloudIaasConfig, DriftConfig, EvalConfig (+31 more)

### Community 3 - "config.yaml"
Cohesion: 0.08
Nodes (63): description, weights, description, weights, qos_archetypes, cloud_iaas, balanced_general, compute_heavy (+55 more)

### Community 4 - "drift.py"
Cohesion: 0.08
Nodes (18): get_lookup_weights(), load_wsdream_dataset2_long(), _degradation_curve(), DriftSequence, run_drift_protocol(), _run_trial(), run_wsdream2_drift_protocol(), find_common_top_choice() (+10 more)

### Community 5 - "stage_figures.py"
Cohesion: 0.15
Nodes (36): apply_publication_style(), _apply_paper_style(), _bold_best_latex(), build_paper_artifacts(), build_stage_artifacts(), export_no_query_untouched_table(), export_paper_tables(), export_stage_tables() (+28 more)

### Community 6 - "tier1_laya.py"
Cohesion: 0.11
Nodes (14): DryRunSweepSystem1, AppConfig, _extract_status_code(), is_rate_limit_or_transient_error(), retry_on_rate_limit(), IndexHit, build_system1_from_config(), LayaDecisionModel (+6 more)

### Community 7 - "test_tiers.py"
Cohesion: 0.12
Nodes (16): main(), _get_backend(), _t0_size(), _idx_factory(), MockBackend, DirectWeightReasoner, SemanticIndex, test_agent_controller_and_cascade_edge_cases() (+8 more)

### Community 9 - "run_stage4_stress.py"
Cohesion: 0.14
Nodes (23): main(), main(), _decision_cost_per_1k(), _evict_t0_ttl_and_capacity(), _load_locked_thresholds(), main(), run_stage4_missingness(), run_stage4_online_stream() (+15 more)

### Community 10 - "skyline.py"
Cohesion: 0.13
Nodes (16): _make_decide_fn(), _agent_fn(), _baseline_fn(), _cascade_fn(), _naive_cache_fn(), skyline(), _skyline_numba(), skyline_then_topsis() (+8 more)

### Community 11 - "wsdream.py"
Cohesion: 0.13
Nodes (19): build_cloud_iaas_catalog(), download_cloud_iaas(), _download_file(), _expand_vantage_items(), _fetch_azure_retail_fallback(), load_cloud_iaas(), load_cloud_iaas_normalized(), _parse_float() (+11 more)

### Community 12 - "qws.py"
Cohesion: 0.12
Nodes (14): normalize_benefit_oriented(), generate_synthetic_qws(), load_qws(), load_qws_normalized(), parse_qws_text(), _sample_bounded(), synthetic_qws_normalized(), synthetic_qws_raw() (+6 more)

### Community 13 - "stress.py"
Cohesion: 0.18
Nodes (14): main(), main(), impute_missing(), inject_missingness(), sample_candidate_pool(), run_missingness_protocol(), run_online_stream_protocol(), run_scalability_protocol() (+6 more)

### Community 14 - "tier1_supervised.py"
Cohesion: 0.14
Nodes (9): _get_embedder(), _build_cloud_iaas_splits(), CloudIaaSTask, SentenceTransformerEmbedder, _l2_normalize(), _l2_normalize(), _project_simplex(), SupervisedWeightRegressor (+1 more)

### Community 15 - "config.yaml"
Cohesion: 0.09
Nodes (23): input_per_1m_usd, output_per_1m_usd, input_per_1m_usd, output_per_1m_usd, gemini-2.5-flash, gemini-4-hydrogen, nvidia/nemotron-3.5-bolt-e4b, nvidia/nemotron-3-ultra-550b-a55b (+15 more)

### Community 16 - "cascade.py"
Cohesion: 0.15
Nodes (10): best_per_pool_oracle_utility(), inject_correlated_missingness(), score_pool(), CascadeController, compute_pool_perception(), CandidatePool, CascadeDecision, test_mcdm_oracle_uses_common_utility_scale() (+2 more)

### Community 17 - "stable.py"
Cohesion: 0.25
Nodes (16): _kendall_tau_top_k(), main(), attribute_failure_mode(), ndcg_at_k(), selected_service_qos(), weight_cosine_similarity(), weight_mae(), _baseline_result() (+8 more)

### Community 18 - "run_stage4_cascade_test.py"
Cohesion: 0.18
Nodes (17): _calibration_bins(), _evaluate_model_pair(), _operator_u(), _oracle_u(), _record(), _record_cascade_dec(), _ref_series(), _is_valid_simplex() (+9 more)

### Community 19 - "config.yaml"
Cohesion: 0.14
Nodes (14): cascade, confidence_agg, confidence_threshold, embedder_model, gemini_decision_api_key_env, gemini_decision_api_version, gemini_decision_mode, gemini_decision_model (+6 more)

### Community 20 - "tasks.py"
Cohesion: 0.22
Nodes (8): get_cloud_iaas_lookup_weights(), get_wsdream_lookup_weights(), _lookup_from_table(), nearest_profile_key(), _tokenize_intent(), HeldOutTask, TaskProfile, test_lookup_tables_and_wsdream_profiles()

### Community 21 - "config.yaml"
Cohesion: 0.17
Nodes (11): agent, k_memory, tool_menu, figures, dpi, formats, show_titles, scalability (+3 more)

### Community 22 - "config.yaml"
Cohesion: 0.20
Nodes (10): drift, degradation_magnitude, degradation_profile, degradation_profiles, degrade_start_round, drift_rounds, n_trials, pool_size (+2 more)

### Community 23 - "config.yaml"
Cohesion: 0.20
Nodes (10): eval, bootstrap_resamples, bootstrap_seed, include_paraphrased_warm, n_passes, n_pools, paraphrases_per_task, pool_size (+2 more)

### Community 24 - "prepare_data.py"
Cohesion: 0.42
Nodes (7): main(), _missing_pct(), _prepare_cloud_iaas(), _prepare_qws(), _prepare_wsdream2(), _sha256_file(), download_qws()

### Community 25 - "config.yaml"
Cohesion: 0.25
Nodes (8): llm, api_key_env, base_url, max_tokens, model, provider, temperature, timeout_s

### Community 26 - "config.yaml"
Cohesion: 0.25
Nodes (8): paths, cloud_iaas_memory_path, data_dir, figures_dir, memory_path, runs_dir, tables_dir, wsdream_memory_path

### Community 27 - "config.yaml"
Cohesion: 0.33
Nodes (6): missingness, fractions, imputation_strategy, n_pools, pool_size, seed

### Community 28 - "config.yaml"
Cohesion: 0.33
Nodes (6): rate_limit, backoff_base_s, backoff_max_s, max_retries, tier1_min_interval_s, tier2_min_interval_s

### Community 29 - "config.yaml"
Cohesion: 0.33
Nodes (6): stability, n_tasks, pool_size, seed, stability_repeats, stability_temperatures

### Community 30 - "config.yaml"
Cohesion: 0.33
Nodes (6): threshold_grid, confidence_thresholds, n_pools, pool_size, seed, similarity_thresholds

### Community 32 - "config.yaml"
Cohesion: 0.40
Nodes (5): wsdream, min_observations, n_pools, pool_size, seed

### Community 34 - "config.yaml"
Cohesion: 0.50
Nodes (4): online_stream, n_requests, rolling_window, seed

### Community 36 - "test_smoke.py"
Cohesion: 0.83
Nodes (3): _run_exp(), test_experiments_dry_run_smoke(), test_stage4_uses_cascade_controller_and_drift_reproducible()

## Knowledge Gaps
- **1 isolated node(s):** `cascade-qos`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 280 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **5 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `CandidatePool` connect `cascade.py` to `metrics.py`, `reasoners.py`, `drift.py`, `tier1_laya.py`, `test_tiers.py`, `_dry_run.py`, `run_stage4_stress.py`, `skyline.py`, `wsdream.py`, `stress.py`, `stable.py`, `run_stage4_cascade_test.py`?**
  _High betweenness centrality (0.097) - this node is a cross-community bridge._
- **Are the 47 inferred relationships involving `CandidatePool` (e.g. with `main()` and `main()`) actually correct?**
  _`CandidatePool` has 47 INFERRED edges - model-reasoned connections that need verification._
- **What connects `cascade-qos` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `metrics.py` be split into smaller, more focused modules?**
  _Cohesion score 0.054358377014172 - nodes in this community are weakly interconnected._
- **Why does `main()` connect `run_stage4_cascade_test.py` to `metrics.py`, `config.py`, `stage_figures.py`, `test_tiers.py`, `_dry_run.py`, `run_stage4_stress.py`, `wsdream.py`, `tier1_supervised.py`, `cascade.py`, `stable.py`, `tier0_index.py`?**
  _High betweenness centrality (0.030) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `CascadeController` (e.g. with `main()` and `main()`) actually correct?**
  _`CascadeController` has 29 INFERRED edges - model-reasoned connections that need verification._
- **Should `reasoners.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06666666666666667 - nodes in this community are weakly interconnected._