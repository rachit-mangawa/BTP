# Research-Grade Cascade-QoS Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (recommended) or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Elevate Cascade-QoS to a publication-worthy, reproducible NL-to-MCDM multi-tier system with zero query-level leakage, mathematically valid 1D CRC, multi-dimensional regret + Pareto Hypervolume evaluation, strong baselines, and unified `CascadeController` execution.

**Architecture:** All Stage 1–4 pipelines execute through a unified `CascadeController` (`src/cascade_qos/tiers/cascade.py`) with optional cache adapters, separating fast-path `PoolPerception` and MCDM strategy routing (`weighted_sum`, `topsis`, `skyline_then_topsis`) from Tier 1/Tier 2 intent inference. Evaluation runs over a family-disjoint 3-way split (`Train` / `Calibration` / `Held-Out Test` + OOD Hard tasks) with raw-score 1D CRC ($\alpha = 0.05, n \ge 50$ families) and reports multi-dimensional regrets, locked-nadir Pareto Hypervolume, and Holm-Bonferroni corrected family-clustered statistics.

**Tech Stack:** Python `>= 3.13`, NumPy, Pandas, SciPy, scikit-learn, Numba, SentenceTransformers, SQLite, pytest.

**Spec:** [2026-12-20-research-grade-cascade-qos-design.md](file:///c:/Users/manga/Projects/github/rachit-mangawa/BTP/docs/superpowers/specs/2026-12-20-research-grade-cascade-qos-design.md)

## Global Constraints

- Python `>= 3.13`; `is_synthetic_data = False` enforced on all held-out datasets and exported run logs.
- `allow_tier2_write_back = false` in all Stage 4 pipelines (ADR-003: Tier 0 is Tier 1 deduplication and latency reduction).
- Deterministic MCDM scoring (`weighted_sum`, `topsis`, `skyline_then_topsis`) outside the LLM.
- Family-disjoint 3-way split: `>= 25` Train families, `>= 50` Calibration families, `>= 50` Held-Out Test families, with `>= 2–3` strings per family (`250–375` total strings).
- All expanded and OOD Hard ground-truth weights must be human-authored / analytically derived from workload specs (never generated or refined by any Tier 2 LLM).
- 1D CRC runs on **raw** Tier 1 confidence scores at $\alpha = 0.05$ over unique Calibration families; $\tau_{\text{esc}}$ is tuned strictly on `Train` via CV.
- "Best-per-pool oracle utility" evaluates each operator's selected service under one common ground-truth utility function (not raw operator scores).
- Phase 1a (`P2.1` + `P1.2`) completes and passes `--dry-run` + `pytest -q` + golden CSV parity *before* Phase 1b (`P3.1` monolith splits) and *before* any paid Phase 3 sweeps.

## Review Focus

1. **Paraphrase leakage across splits:** If two paraphrases of the same intent family land in `Calibration` and `Held-Out Test`, Tier 0's `0.85` cosine hit rate is artificially inflated. *Pinned to Task 6 (`test_family_disjoint_split_has_zero_overlap`).*
2. **Non-comparable MCDM raw score scales:** Comparing `topsis` `[0,1]` closeness to `weighted_sum` raw scores corrupts best-per-pool oracle regret. *Pinned to Task 2 (`test_mcdm_oracle_uses_common_utility_scale`).*
3. **CRC collapse to $\tau_{\text{write}} = 1.0$:** Running CRC at $\alpha = 0.01$ with $n < 99$ families or on isotonic-overfitted scores breaks exchangeability or triggers trivial gating. *Pinned to Task 7 (`test_crc_raw_scores_alpha_005_feasible`).*
4. **Tier 0 write-back leakage in paraphrase ablation:** Writing Tier 2 weights into Tier 0 when `allow_tier2_write_back=False` violates ADR-003. *Pinned to Task 2 (`test_paraphrase_seeding_respects_allow_t2_wb`).*
5. **Pareto Hypervolume drift across baseline edits:** Computing nadir bounds from observed baselines shifts existing Hypervolume scores whenever a baseline is added/removed. *Pinned to Task 4 (`test_pareto_hypervolume_uses_locked_nadir`).*

---

## Phase 1a: Code Unification & Stage 4 Bug Fixes (No Paid Sweeps)

### Task 1: Unify Stage 1–4 Execution Through `CascadeController` & Add Reproducibility Scripts (`P2.1`)

**Files:**
- Modify: `src/cascade_qos/tiers/cascade.py`
- Modify: `experiments/run_stage4_tuning.py`
- Modify: `experiments/run_stage4_cascade_test.py`
- Create: `experiments/run_stage4_wsdream2_drift.py`
- Create: `experiments/run_stage4_stability.py`
- Modify: `tests/test_smoke.py`

**Interfaces:**
- Consumes: `Tier1DecisionCache`, `Tier2LLMCache`, `SemanticIndex`, `ExactHashIndex`.
- Produces: `CascadeController.decide_with_caches(query: str, pool: CandidatePool, t1_cache: Optional[Tier1DecisionCache], t2_cache: Optional[Tier2LLMCache], strategy_override: Optional[str]) -> CascadeDecision`.

- [ ] **Step 1: Write the failing test**

```python
def test_stage4_uses_cascade_controller_and_drift_reproducible(tmp_path):
    from cascade_qos.tiers.cascade import CascadeController
    assert hasattr(CascadeController, "decide_with_caches")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_smoke.py::test_stage4_uses_cascade_controller_and_drift_reproducible -v`
Expected: FAIL with `AssertionError`

- [ ] **Step 3: Implement `CascadeController.decide_with_caches` and wire `run_stage4_tuning.py` / `run_stage4_cascade_test.py` through it**

Route Tier 0/1/2 decisions, write-back gating (`tau_write`, `allow_tier2_write_back`), and `strategy_override` through `CascadeController`, removing the inline routing loops in `experiments/run_stage4_*.py`. Create `experiments/run_stage4_wsdream2_drift.py` (fixing the `9003`/`9004` `global_fixed` identity bug and legacy `"laya"` label) and `experiments/run_stage4_stability.py`. Add Stage 1–4 `--dry-run` + `stage_figures.py` checks to `tests/test_smoke.py`.

- [ ] **Step 4: Run test and dry-run verification**

Run: `pytest tests/test_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/tiers/cascade.py experiments/run_stage4_tuning.py experiments/run_stage4_cascade_test.py experiments/run_stage4_wsdream2_drift.py experiments/run_stage4_stability.py tests/test_smoke.py
git commit -m "refactor: unify Stage 4 through CascadeController and add drift/stability scripts"
```

---

### Task 2: Fix Stage 4 Bugs, Real Timings & MCDM Strategy Routing (`P1.2`)

**Files:**
- Modify: `src/cascade_qos/tiers/cascade.py`
- Modify: `src/cascade_qos/eval/metrics.py`
- Modify: `experiments/run_stage4_cascade_test.py`
- Test: `tests/test_tiers.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `CascadeController.decide_with_caches`, `score_pool`, `PoolPerception`.
- Produces: `compute_pool_perception(pool: CandidatePool) -> PoolPerception`, `best_per_pool_oracle_utility(pool: CandidatePool, reference_weights: dict, attribute_cols: Sequence[str]) -> float`.

- [ ] **Step 1: Write the failing tests**

```python
def test_paraphrase_seeding_respects_allow_t2_wb():
    # Assert Tier 2 weights are never written to Tier 0 when allow_tier2_write_back=False
    ...

def test_mcdm_oracle_uses_common_utility_scale(sample_pool, sample_weights, sample_cols):
    from cascade_qos.eval.metrics import best_per_pool_oracle_utility
    u = best_per_pool_oracle_utility(sample_pool, sample_weights, sample_cols)
    assert 0.0 <= u <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tiers.py::test_paraphrase_seeding_respects_allow_t2_wb tests/test_eval.py::test_mcdm_oracle_uses_common_utility_scale -v`
Expected: FAIL

- [ ] **Step 3: Implement bug fixes, real `score_pool()` timing, and MCDM routing**

1. Guard paraphrase seeding in `run_stage4_cascade_test.py` with `if allow_t2_wb:`.
2. Apply consistent write-back gating controls to `margin_router_t0_t2` and `cascade_local_t1_t2`.
3. Replace hardcoded `+ 1.0` / `+ 0.8` ms with `time.perf_counter()` around `score_pool()`.
4. Compute lightweight `PoolPerception` (`outlier_fraction`, `conflict_score`) on fast paths in `CascadeController` and route outlier-heavy pools to `topsis` / `skyline_then_topsis`.
5. Implement `best_per_pool_oracle_utility()` by evaluating each operator's selected service under the common ground-truth weighted-sum utility function (never raw operator scores).

- [ ] **Step 4: Run full test suite & verify golden CSV parity**

Run: `pytest -q`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/tiers/cascade.py src/cascade_qos/eval/metrics.py experiments/run_stage4_cascade_test.py tests/test_tiers.py tests/test_eval.py
git commit -m "fix: enforce ADR-003 in paraphrase ablation, time score_pool, and activate MCDM routing"
```

---

## Phase 1b: Zero-Behavior-Change Monolith Splits (`P3.1`)

### Task 3: Split `protocols.py` & `tier2_llm.py` and Archive Legacy QWS Runners

**Files:**
- Create: `src/cascade_qos/eval/stable.py`, `src/cascade_qos/eval/drift_eval.py`, `src/cascade_qos/eval/stress.py`
- Modify: `src/cascade_qos/eval/protocols.py` (re-export shim for backward compatibility)
- Create: `src/cascade_qos/tiers/backends.py`, `src/cascade_qos/tiers/memory.py`, `src/cascade_qos/tiers/reasoners.py`, `src/cascade_qos/tiers/tier2_cache.py`
- Modify: `src/cascade_qos/tiers/tier2_llm.py` (re-export shim)
- Modify: `config.yaml` (prune unused legacy QWS sections)

**Interfaces:**
- Produces: Identical public symbols re-exported from `protocols.py` and `tier2_llm.py`.

- [ ] **Step 1: Snapshot golden `--dry-run` outputs before refactoring**

Run: `pytest -q` and save dry-run CSV checksums.

- [ ] **Step 2: Split `protocols.py` (947 lines) and `tier2_llm.py` (1,112 lines) with backward-compatible shims**

Keep all existing public signatures and imports intact. Archive legacy QWS-only runners (`run_stable.py`, `run_sweep.py`, `figures.py`, `tables.py`) to `experiments/legacy/` and prune dead sections from `config.yaml`.

- [ ] **Step 3: Run `pytest -q` and verify zero behavior change**

Run: `pytest -q`
Expected: PASS with identical dry-run outputs.

- [ ] **Step 4: Commit**

```bash
git add src/cascade_qos/ experiments/ config.yaml
git commit -m "refactor: split protocols and tier2_llm monoliths and archive legacy QWS scripts"
```

---

## Phase 2: Multi-Dimensional Regret, Telemetry & Systems Stress Tests (`P0.3` + `P2.2`)

### Task 4: Multi-Dimensional Regret Suite, Locked-Nadir Hypervolume & Compliance Table (`P0.3`)

**Files:**
- Modify: `src/cascade_qos/eval/metrics.py`
- Modify: `src/cascade_qos/analysis/stage_figures.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Produces: `compute_regret_vector(...) -> dict[str, float]`, `pareto_hypervolume(points: np.ndarray, nadir: tuple[float, float, float]) -> float`, `holm_bonferroni(p_values: Sequence[float]) -> list[float]`, `build_no_query_untouched_table(...) -> pd.DataFrame`.

- [ ] **Step 1: Write the failing tests**

```python
def test_pareto_hypervolume_uses_locked_nadir():
    from cascade_qos.eval.metrics import pareto_hypervolume
    nadir = (0.10, 0.30, 1000.0)  # locked (regret, cost_per_1k, p95_ms)
    hv1 = pareto_hypervolume(np.array([[0.01, 0.05, 50.0]]), nadir)
    hv2 = pareto_hypervolume(np.array([[0.01, 0.05, 50.0], [0.09, 0.25, 900.0]]), nadir)
    assert hv2 >= hv1 > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval.py::test_pareto_hypervolume_uses_locked_nadir -v`
Expected: FAIL

- [ ] **Step 3: Implement regret vector, locked-nadir Hypervolume, Holm-Bonferroni, Cliff's delta, token/tail-latency logging, and Compliance Table**

Implement Cost Regret, Latency SLA Regret (using p50/p95/p99), Routing/Escalation Regret, Cache Poisoning Regret, Instability/Missingness Regret, MCDM Operator Regret, 3-Profile Normalized Composite Regret, Holm-Bonferroni correction, paired median differences with 95% bootstrap CIs, exact `prompt_tokens`/`completion_tokens` logging, and the "No Query Left Untouched" compliance table (`% valid`, `% fallback`, `max regret`, `p99 ms`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/eval/metrics.py src/cascade_qos/analysis/stage_figures.py tests/test_eval.py
git commit -m "feat: add multi-dimensional regret suite, locked-nadir hypervolume, and compliance table"
```

---

### Task 5: Wire `scalability`, MCAR + Correlated `missingness`, and `online_stream` into Stage 4 (`P2.2`)

**Files:**
- Modify: `src/cascade_qos/eval/stress.py`
- Create: `experiments/run_stage4_stress.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `CascadeController.decide_with_caches`, `compute_regret_vector`.
- Produces: `inject_correlated_missingness(pool: CandidatePool, col: str, frac: float, seed: int) -> CandidatePool`.

- [ ] **Step 1: Write the failing test**

```python
def test_correlated_missingness_drops_block(sample_pool):
    from cascade_qos.eval.stress import inject_correlated_missingness
    corrupted = inject_correlated_missingness(sample_pool, col="network_gbps", frac=0.25, seed=42)
    assert corrupted.df["network_gbps"].isna().sum() >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval.py::test_correlated_missingness_drops_block -v`
Expected: FAIL

- [ ] **Step 3: Implement correlated missingness & `run_stage4_stress.py`**

Wire `scalability` (`[25, 100, 500, 2507]`), MCAR (`10%`, `25%`) + block/provider-correlated missingness, and `online_stream` (non-stationary arrivals + cache TTL/eviction) into `experiments/run_stage4_stress.py`.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/eval/stress.py experiments/run_stage4_stress.py tests/test_eval.py
git commit -m "feat: wire scalability, correlated missingness, and online_stream into Stage 4"
```

---

## Phase 3: Expanded Disjoint Benchmark, Query-Level CRC & Live Sweeps (`P0.1` + `P0.2` + `P1.1`)

### Task 6: Family-Disjoint 3-Way Benchmark & Human-Authored OOD Hard Tasks (`P0.1`)

**Files:**
- Modify: `src/cascade_qos/data/tasks.py`
- Test: `tests/test_data.py`

**Interfaces:**
- Produces: `CLOUD_IAAS_SPLITS: dict[str, list[CloudIaaSTask]]` with keys `"train"` ($\ge 25$ families), `"cal"` ($\ge 50$ families), `"test"` ($\ge 50$ families, including OOD Hard tasks), each family having $\ge 2\text{--}3$ paraphrases (`250–375` total strings).

- [ ] **Step 1: Write the failing test**

```python
def test_family_disjoint_split_has_zero_overlap():
    from cascade_qos.data.tasks import CLOUD_IAAS_SPLITS
    f_train = {t.family_id for t in CLOUD_IAAS_SPLITS["train"]}
    f_cal = {t.family_id for t in CLOUD_IAAS_SPLITS["cal"]}
    f_test = {t.family_id for t in CLOUD_IAAS_SPLITS["test"]}
    assert len(f_train) >= 25 and len(f_cal) >= 50 and len(f_test) >= 50
    assert f_train.isdisjoint(f_cal) and f_cal.isdisjoint(f_test) and f_train.isdisjoint(f_test)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_data.py::test_family_disjoint_split_has_zero_overlap -v`
Expected: FAIL

- [ ] **Step 3: Author expanded tasks & OOD Hard slice in `src/cascade_qos/data/tasks.py`**

Human-author/analytically derive ground-truth weights for `>= 125` unique families (`250–375` strings) including OOD Hard tasks outside the 6-archetype convex hull, strictly isolated in `"test"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/data/tasks.py tests/test_data.py
git commit -m "feat: add family-disjoint 3-way Cloud IaaS benchmark with OOD Hard tasks"
```

---

### Task 7: Query-Level Raw-Score 1D CRC & `Train`-CV $\tau_{\text{esc}}$ Tuning (`P0.2`)

**Files:**
- Modify: `experiments/run_stage4_tuning.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `CLOUD_IAAS_SPLITS["train"]`, `CLOUD_IAAS_SPLITS["cal"]`, `CascadeController.decide_with_caches`.
- Produces: `results/runs/stage4_locked_params.json` with `tau_write_crc_alpha_005` and `Train`-CV `tau_t1_star`.

- [ ] **Step 1: Write the failing test**

```python
def test_crc_raw_scores_alpha_005_feasible():
    from cascade_qos.eval.metrics import crc_threshold_raw
    # 50 calibration families with 1 error -> (1 + 1) / 51 = 0.0392 <= 0.05
    tau = crc_threshold_raw(confs=[0.5]*5 + [0.8]*45, losses=[1.0] + [0.0]*49, alpha=0.05)
    assert tau < 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_eval.py::test_crc_raw_scores_alpha_005_feasible -v`
Expected: FAIL

- [ ] **Step 3: Implement `crc_threshold_raw` and update `run_stage4_tuning.py`**

Compute pool-averaged binary risk ($\mathbb{I}[\text{regret} > 0.01]$) per unique Calibration family on raw Tier 1 scores at $\alpha = 0.05$; tune $\tau_{\text{esc}}$ on `Train` via CV.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_eval.py::test_crc_raw_scores_alpha_005_feasible -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/eval/metrics.py experiments/run_stage4_tuning.py tests/test_eval.py
git commit -m "feat: implement family-level raw-score 1D CRC at alpha=0.05 and Train-CV tau_esc"
```

---

### Task 8: Supervised & Non-Decoupled Baselines, Multi-Model Sweeps & Final Stage 4 Run (`P1.1`)

**Files:**
- Create: `src/cascade_qos/tiers/tier1_supervised.py`
- Modify: `experiments/run_stage4_cascade_test.py`
- Modify: `src/cascade_qos/analysis/stage_figures.py`
- Test: `tests/test_tiers.py`

**Interfaces:**
- Produces: `SupervisedWeightRegressor` (Ridge/MLP on `Train` embeddings), `NonDecoupledLLMCascade` (`small -> large` with identical 6-check validation, retry budget, and end-to-end wall-clock timing).

- [ ] **Step 1: Write the failing tests**

```python
def test_supervised_regressor_outputs_simplex_weights():
    from cascade_qos.tiers.tier1_supervised import SupervisedWeightRegressor
    ...
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tiers.py::test_supervised_regressor_outputs_simplex_weights -v`
Expected: FAIL

- [ ] **Step 3: Implement baselines, multi-LLM/multi-embedder sweeps, `5–10` shuffled arrival seeds, and run full Stage 4**

Run `experiments/run_stage4_tuning.py`, `experiments/run_stage4_cascade_test.py`, `experiments/run_stage4_stress.py`, `experiments/run_stage4_wsdream2_drift.py`, `experiments/run_stage4_stability.py`, and `python -m cascade_qos.analysis.stage_figures`.

- [ ] **Step 4: Run full test suite & verify paper artifacts**

Run: `pytest -q`
Expected: PASS, and all CSV/LaTeX tables + compliance table generated cleanly.

- [ ] **Step 5: Commit**

```bash
git add src/cascade_qos/ experiments/ results/ tests/
git commit -m "feat: add supervised and non-decoupled baselines and regenerate Stage 4 paper artifacts"
```
