# Graph Report & Research Readiness Audit — Cascade-QoS (BTP)

**Date:** 2026-12-20  
**Scope:** Full primary-source audit of `graphify-out/GRAPH_REPORT.md`, `src/cascade_qos/`, `experiments/`, `config.yaml`, `results/runs/`, and `results/tables/paper/`.

---

## 1. What `GRAPH_REPORT.md` Reveals About the Codebase

`graphify-out/GRAPH_REPORT.md` reports `760` nodes, `2,141` edges, `35` communities (`84% EXTRACTED`, `16% INFERRED`, avg confidence `0.89`), and **0 import cycles**. Its core God Nodes (`CandidatePool` with 67 edges, `load_config()` with 39, `AgentController` with 31, `CascadeController` with 24, `SemanticIndex` with 24) accurately reflect the domain model. However, inspecting the underlying files explains several structural anomalies in the report:

1. **Two Disconnected Codebases (Legacy QWS vs. Stage 1–4 Cloud IaaS):**
   - `CascadeController` (`src/cascade_qos/tiers/cascade.py`) is only called by legacy scripts (`experiments/run_stable.py`, `experiments/run_drift.py`, `experiments/run_stress_tests.py`, and `src/cascade_qos/eval/protocols.py`).
   - The active Stage 1–4 pipeline (`experiments/run_stage4_tuning.py` and `experiments/run_stage4_cascade_test.py`) **bypasses `CascadeController`** and re-implements the cascade loop inline (e.g., `run_stage4_cascade_test.py` lines 180–335 and 443–510).
   - `tests/test_smoke.py` only exercises the legacy `--dry-run` scripts and `experiments/build_artifacts.py`, leaving `run_stage1..4` and `src/cascade_qos/analysis/stage_figures.py` uncovered by smoke tests.
   - `config.yaml` lines 87–149 (`eval`, `drift`, `sweep`, `stability`, `scalability`, `missingness`, `online_stream`, `threshold_grid`) are unused by Stage 1–4, appearing in `GRAPH_REPORT.md` as fragmented small communities (Communities 16–31).

2. **Low-Cohesion Monoliths Flagged by Graphify:**
   - **Community 0 (`protocols.py`, cohesion `0.07`, 57 nodes):** `src/cascade_qos/eval/protocols.py` (947 lines) bundles 7 separate evaluation protocols alongside experiment `main()` entrypoints that only call 1–2 protocols each.
   - **Community 1 (`tier1_gemini_decision.py`, cohesion `0.05`, 22 nodes):** Mixes `GeminiDecisionModel`, `build_system1_from_config()`, `DEFAULT_QOS_ARCHETYPES`, `rate_limit.py` utilities, and `experiments/_dry_run.py` mocks.
   - **`src/cascade_qos/tiers/tier2_llm.py` (1,112 lines):** Bundles 4 LLM backends, `MemoryStore`, `DirectWeightReasoner` (the `ConvexBlender` in `ARCHITECTURE.md`), legacy `ClassificationReasoner`, `SQLiteCache`, `AgentController`, and `Tier2LLMCache`.

3. **Artifact & Reproducibility Gaps:**
   - `results/runs/stage4_wsdream2_real_drift.csv` and `results/runs/stage4_cloud_iaas_stability.csv` are consumed by `src/cascade_qos/analysis/stage_figures.py` (generating Paper Fig. 5 and Table 3), but **no script in `experiments/` or `src/` currently generates either file**.
   - In `results/runs/stage4_wsdream2_real_drift.csv`, row 5 logs `tier="laya"` (legacy naming), and trials `9003` and `9004` show `cascade` producing identical `trace_json`, `round_regrets_json`, and `cumulative_drift_regret` (`0.123937`, `0.621535`) as `global_fixed`.

---

## 2. Subtle Implementation Bugs Found in Stage 4

- **ADR-003 violation in paraphrase ablation (`experiments/run_stage4_cascade_test.py` lines 446–458):** When seeding `idx_c_para` and `idx_e_para`, if `p1_seed.confidence < tau_t1`, the script writes `p2_seed.weights` into Tier 0 without checking `allow_t2_wb`, contradicting `results/runs/stage4_locked_params.json` (`"allow_tier2_write_back": false`).
- **Unconditional write-back in local baselines (`experiments/run_stage4_cascade_test.py` lines 235–254, 312–334):** `cascade_local_t1_t2` and `margin_router_t0_t2` write every prediction (including `llm` and low-margin `local_embed`) to Tier 0 without a write-back gate, inflating `margin_router_t0_t2` warm poison to `3.60%` in `results/tables/paper/table2_ablations_and_calibration.csv`.
- **Hardcoded MCDM latency & unused strategy selection (`experiments/run_stage4_cascade_test.py`):** Most branches add hardcoded `+ 1.0` ms (cold) or `+ 0.8` ms (warm) rather than timing `score_pool()`, and pass `strategy_override="weighted_sum"` everywhere even though Tier 1 and Tier 2 still spend tokens predicting `mcdm_strategy` / `strategy`.

---

## 3. Research & Experimental Gaps (What Limits Publication Readiness)

1. **Query-Level Data Leakage Between Calibration and Test:**
   - `CLOUD_IAAS_TASKS` (`src/cascade_qos/data/tasks.py`) has **24 tasks** (8 easy, 8 medium, 8 hard) + **48 paraphrases** (`experiments/run_stage3_indexer_decision.py`) = **72 unique query strings** (`results/cache/tier1_decision_cache.jsonl` has 72 lines).
   - `run_stage4_tuning.py` (pools `7000..7009`) and `run_stage4_cascade_test.py` (pools `7010..7029`) split **only by candidate pool**, evaluating the **exact same 72 query strings** in both calibration and test.
   - `Tier2LLMCache.predict()` (`src/cascade_qos/tiers/tier2_llm.py` line 1065) keys on `(provider, model, reasoner_mode:prop_tag, schema_hash, task_description, temperature)`—not `candidate_pool`—so all 20 test pools reuse the cached Tier 1/Tier 2 weight vectors from calibration. Thus `results/runs/stage4_heldout_calibration.json` (`n_obs=1440`, `post_ece=0.0285`) is not held-out over queries/intents, and isotonic calibration collapses all 1,440 observations into a single post-calibration bin (`[0.9, 1.0]`).

2. **Weak Statistical Significance & Cost-Accuracy Tradeoff (`results/tables/paper/significance_tests.json`, `results/tables/paper/table1_main_comparison.csv`):**
   - `Mixed + LLM (Ours)` (`0.9635` Top-1, `$0.0979/1k`) is **not statistically significantly better** than `Mixed` (`0.9542` Top-1, `$0.0125/1k`) on Wilcoxon tests: `overall_top1_p = 0.0758`, `hard_top1_p = 0.0689`, `regret_p = 0.0869`.
   - `Mixed + LLM (Ours)` vs. `Full Decision` (`0.9521` Top-1, `$0.0500/1k`) is **nearly 2x more expensive** with `regret_p = 0.1005` (not significant).
   - In `results/tables/paper/table2_ablations_and_calibration.csv`, `Exact-Hash T0 Ablation` achieves `0.9630` Top-1 at `0.8 ms` P50 (vs. `0.9635` at `12.9 ms` for Semantic T0), so Semantic T0 only differentiates itself on the paraphrased warm stream (`45.8%` vs. `0.0%` hit rate).

3. **Conformal Risk Control (CRC) Exchangeability Violation:**
   - `run_stage4_tuning.py` computes `_crc_tau_write` over `n = 720` observations (72 queries repeated across 10 pools), where Tier 1's prediction is identical across all 10 pools for a given query. This violates CRC's exchangeability assumption. Moreover, `tau_write_crc_alpha_001 = 0.5953` (`results/runs/stage4_locked_params.json`), whereas `tau_write_star = 0.70` was selected by grid search, making CRC non-binding.

4. **Archetype Circularity & Missing Baselines:**
   - All 16 easy/medium tasks use `CLOUD_IAAS_LOOKUP_TABLE[archetype_key]`, and `iaas_hard_08` equals `balanced_general` in `config.yaml`, leaving only **7** non-archetype tasks (`iaas_hard_01..07`) that test out-of-archetype blending.
   - Missing baselines: (a) a supervised lightweight router/regressor (e.g., Ridge/MLP or fine-tuned small LM on `(query -> w)`), (b) a standard FrugalGPT/RouteLLM-style LLM cascade (`small LLM -> large LLM`) without archetype decoupling, and (c) multi-LLM / multi-embedder Stage 4 evaluations (currently only `gemini-decision-1` + `gemini-2.5-flash`).

5. **Unrun Systems Stress Tests:**
   - `scalability` (note `SemanticIndex.query()` in `tier0_index.py` lines 100–125 does a full SQLite `SELECT *` + Python loop), `missingness`, `online_stream`, and MCDM strategy ablations (`topsis`, `skyline_then_topsis`) are implemented in `eval/protocols.py` and `config.yaml` but not wired into Stage 4.

---

## 4. Highest-Leverage Upgrades for Publication

1. **Query-Disjoint Benchmark & OOD Hard Tasks:** Expand `CLOUD_IAAS_TASKS` to 150–300+ queries with strict query-disjoint train/calibration/test splits, plus out-of-convex-hull Hard tasks to test `ConvexBlender` limits vs. constrained direct regression.
2. **Valid Query-Level CRC & Pareto-Optimal Thresholding:** Compute CRC risk at the unique-query level (exchangeable) and use CRC/Learn-Then-Test to directly bind $\tau_{\text{write}}$ / $\tau_{\text{esc}}$.
3. **Stronger Baselines & Cost-Matched Comparisons:** Add a supervised embedding/small-LM weight regressor and a standard non-decoupled LLM cascade; evaluate 2–3 Tier 2 LLMs and embedders; tune $\tau_{\text{esc}}$ for cost-matched comparisons against `Full Decision` (`$0.05/1k`).
4. **Architectural Unification & Reproducibility:** Route Stage 1–4 through `CascadeController`, add scripts to deterministically regenerate `stage4_wsdream2_real_drift.csv` and `stage4_cloud_iaas_stability.csv`, fix the `allow_t2_wb` paraphrase bug, and either activate `topsis`/`skyline_then_topsis` selection or drop unused `strategy` tokens.
5. **Module Cleanup:** Split `protocols.py` (947 lines) and `tier2_llm.py` (1,112 lines) and archive legacy QWS-only scripts so `GRAPH_REPORT.md` and `tests/test_smoke.py` reflect the true active architecture.
