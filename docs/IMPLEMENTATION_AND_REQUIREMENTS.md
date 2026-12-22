# Cascade-QoS: Implementation Guide, Requirements & Runbook

**Branch:** `feat/research-grade-cascade-qos`  
**Spec:** [2026-12-20-research-grade-cascade-qos-design.md](superpowers/specs/2026-12-20-research-grade-cascade-qos-design.md)  
**Plan:** [2026-12-20-research-grade-cascade-qos.md](superpowers/plans/2026-12-20-research-grade-cascade-qos.md)  
**Decisions (ADRs 005–008):** [DECISIONS.md](DECISIONS.md) (continuing `ADR-001`–`ADR-004` in [ARCHITECTURE.md](../ARCHITECTURE.md))

---

## 1. System Requirements & Constraints

### Runtime & Environment
- **Python:** `>= 3.13` (managed via `uv` and [pyproject.toml](../pyproject.toml)).
- **Datasets (Non-Synthetic Guard):** Real Cloud IaaS (`105,715` rows, 7 attrs), WS-DREAM 2 (`30,287,611` rows, 2 attrs), and QWS v2 (`2,507` rows, 9 attrs) downloaded via `experiments/prepare_data.py`. All held-out evaluations and exported CSVs enforce `is_synthetic_data = False`.
- **API Keys (`.env`):** Required only for live Tier 1/Tier 2 LLM sweeps (`GEMINI_API_KEY`, `GROQ_API_KEY`, etc.). All unit tests, `--dry-run` pipelines, local Tier 0 embeddings (`all-MiniLM-L6-v2`), and `SupervisedWeightRegressor` run offline without API keys.

### Architectural & Research Invariants
- **ADR-003 (Zero-Poisoning Tier 0):** `allow_tier2_write_back = False` across all Stage 4 pipelines. Tier 0 (`SemanticIndex`) acts strictly as **Tier 1 deduplication and latency reduction**, never caching Tier 2 blends.
- **Deterministic MCDM Scoring:** `weighted_sum`, `topsis`, and `skyline_then_topsis` execute deterministically outside the LLM (`src/cascade_qos/mcdm/`).
- **Family-Disjoint 3-Way Split:** `CLOUD_IAAS_SPLITS` enforces zero `family_id` overlap across `Train` (`25` families / `75` strings), `Calibration` (`50` families / `150` strings), and `Held-Out Test` (`50` families / `150` strings, including `20` LP-verified OOD Hard tasks).
- **Valid Finite-Sample CRC:** 1D CRC runs on **raw** Tier 1 confidence scores at $\alpha = 0.05$ over the `50` unique Calibration families; $\tau_{\text{esc}}$ and $\tau_{\text{t1\_cost\_matched}}$ are tuned strictly on `Train` via 5-fold CV.
- **Common-Utility Oracle:** Best-per-pool MCDM oracle utility (`best_per_pool_oracle_utility`) evaluates each operator's top-1 selection under one common ground-truth weighted-sum utility function (never raw operator score scales).

---

## 2. What Was Built & How It Works

### A. Unified Cascade Execution & MCDM Routing (`src/cascade_qos/tiers/cascade.py`)
- **`CascadeController.decide_with_caches(...)`** unifies live and cached Stage 4 execution:
  1. **Tier 0 (`SemanticIndex` / `ExactHashIndex`):** Cosine similarity lookup ($\ge \tau_{\text{t0}}$); hits re-run `compute_pool_perception` + `select_mcdm_strategy` on the live pool `S_t` so cached weights remain invariant to pool drift.
  2. **Tier 1 (`Tier1DecisionCache` / `GeminiDecisionModel` / `LocalEmbeddingTier1`):** Predicts intent weights $w_1$ and raw confidence $c_1$. If $c_1 \ge \tau_{\text{esc}}$, serves $w_1$; if $c_1 \ge \tau_{\text{write}}$ and `allow_write_back=True`, admits $(e, w_1)$ to Tier 0.
  3. **Tier 2 (`Tier2LLMCache` / `AgentController` + `DirectWeightReasoner`):** Triggered when $c_1 < \tau_{\text{esc}}$, constrained to convex archetype blending (`allow_tier2_write_back=False`), and validated by the 6-check gate (`validation.py`).
  4. **MCDM Dispatch (`score_pool`):** Routes pools via `select_mcdm_strategy` (`weighted_sum`, `topsis`, or `skyline_then_topsis`) using `PoolPerception` (`outlier_fraction`, `conflict_score`) and measures actual `time.perf_counter()` latency.

### B. Modularized Codebase (`src/cascade_qos/`)
- **`eval/` split:** Monolithic `protocols.py` (947 lines) decomposed into `eval/stable.py`, `eval/drift_eval.py`, and `eval/stress.py` (plus `inject_correlated_missingness` for block/provider column outages).
- **`tiers/` split:** Monolithic `tier2_llm.py` (1,112 lines) decomposed into `tiers/backends.py`, `tiers/memory.py`, `tiers/reasoners.py`, and `tiers/tier2_cache.py`.
- **`analysis/` split:** Monolithic `stage_figures.py` decomposed into `analysis/stage_plots.py`, `analysis/paper_figures.py`, and `analysis/paper_tables.py`, with `analysis/stage_figures.py` preserved as the CLI and public re-export entrypoint.
- **`experiments/` & legacy isolation:** Shared Stage 4 helpers extracted to `experiments/_stage4_common.py`; legacy QWS-only scripts (`build_artifacts.py`, `run_drift.py`, `run_stability.py`, `run_stable.py`, `run_stress_tests.py`, `run_sweep.py`) archived under `experiments/legacy/`, and unused `sweep:` config pruned from `config.yaml`.

### C. Family-Disjoint Benchmark, Raw-Score CRC & Baselines
- **`CLOUD_IAAS_SPLITS` (`src/cascade_qos/data/cloud_iaas_splits.py`, `tasks.py`):** `125` unique intent families (`375` strings) with analytically derived simplex weights. `20` OOD Hard tasks (`is_ood=True`) reside strictly in `"test"` and are LP-verified to lie outside the convex hull of the 6 seen archetypes.
- **`crc_threshold_raw` (`src/cascade_qos/eval/metrics.py`):** Enforces $\frac{n}{n+1}\hat{R}_n(\tau) + \frac{1}{n+1} \le \alpha$ at $\alpha = 0.05$ over pool-averaged binary risk ($\mathbb{I}[\text{regret} > 0.01]$) per unique Calibration family.
- **Baselines (`src/cascade_qos/tiers/tier1_supervised.py`):**
  - `SupervisedWeightRegressor`: Ridge/MLP on L2-normalized `Train` embeddings predicting simplex weights.
  - `NonDecoupledLLMCascade`: `small -> large` LLM cascade with identical 6-check `validate_agent_output`, retry budget, rate-limit overhead subtraction, and query-level memoization.
  - Multi-LLM (`--tier2-models`) and multi-embedder (`--embedder-models`) sweep support in `experiments/run_stage4_cascade_test.py`.

### D. Multi-Dimensional Regret, Hypervolume & Artifacts
- **8D Regret Suite (`metrics.py`):** `compute_regret_vector` tracks Selection Quality, Cost, Latency SLA, Routing/Escalation, Cache Poisoning, Drift, Instability/Missingness, and MCDM Operator regrets.
- **Headline & Statistical Rigor:** Fixed-nadir 3D `pareto_hypervolume` (`DEFAULT_LOCKED_NADIR = (0.10, 0.30, 1000.0)` using `p95` latency), `composite_regret_profiles` (`cost_first`, `latency_critical`, `accuracy_first`), family-clustered Wilcoxon + `holm_bonferroni` + `cliffs_delta`, and `build_no_query_untouched_table` (`table4_no_query_untouched.{csv,tex}` separating `Stable (Cold)`, `Stable (Warm)`, and `OOD Hard`).
- **Reproducibility & Stress Runners:** Added `experiments/run_stage4_stress.py`, `experiments/run_stage4_wsdream2_drift.py`, and `experiments/run_stage4_stability.py`.

### E. Test Suite (`tests/`)
Reorganized into 8 focused modules + `conftest.py` (`55` tests total, **55 passed, 0 skipped, 0 warnings**):
- `test_data.py` (`12`), `test_mcdm.py` (`4`), `test_tiers.py` (`11`), `test_cascade.py` (`7`), `test_eval.py` (`11`), `test_stress_and_drift.py` (`4`), `test_figures.py` (`4`), `test_smoke.py` (`2`).

---

## 3. Commands & Runbook

Run all commands from the worktree root (`.worktrees/research-grade-cascade-qos`):

| Command | Purpose |
| :--- | :--- |
| `uv run python experiments/prepare_data.py` | Download and verify real Cloud IaaS, WS-DREAM 2, and QWS datasets |
| `uv run pytest -q` | Run full 55-test suite (offline, 0 warnings, 0 skips) |
| `uv run python experiments/run_stage4_tuning.py --dry-run` | Verify `Train`-CV + raw-score 1D CRC tuning offline |
| `uv run python experiments/run_stage4_tuning.py` | Run live Stage 4 calibration and lock `stage4_locked_params.json` |
| `uv run python experiments/run_stage4_cascade_test.py` | Run live 50-family held-out test, OOD Hard slice, and baselines |
| `uv run python experiments/run_stage4_stress.py` | Run scalability, MCAR + correlated missingness, and online stream |
| `uv run python experiments/run_stage4_wsdream2_drift.py` | Regenerate `stage4_wsdream2_real_drift.csv` |
| `uv run python experiments/run_stage4_stability.py` | Regenerate `stage4_cloud_iaas_stability.csv` |
| `uv run python -m cascade_qos.analysis.stage_figures` | Regenerate all paper figures (`fig1`–`fig8`) and LaTeX tables (`table1`–`table6`) |

---

## 4. Known Gotchas & Remaining Work

- **Pre-branch `results/` preserved:** Committed `results/runs/` and `results/tables/paper/` were intentionally *not* overwritten with `--dry-run` mock outputs. Run the live Stage 4 commands above with `.env` API keys to populate the new 50-family, OOD Hard, and stress artifacts.
- **Manuscript sync:** Update `btp/main.tex` once live Stage 4 tables and figures are regenerated.
- **Graphify maintenance:** Run incremental AST updates and prune nodes lacking `source_file` before regenerating `graphify-out/GRAPH_REPORT.md` (see [ARCHITECTURE.md](../ARCHITECTURE.md)).
