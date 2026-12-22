# Design Spec: Elevating Cascade-QoS to a Publication-Grade Research System

**Date:** 2026-12-20  
**Status:** Locked Baseline (Ready for Implementation Planning)  
**Primary Audit Reference:** [2026-12-20-graph-and-research-audit.md](file:///c:/Users/manga/Projects/github/rachit-mangawa/BTP/docs/research/2026-12-20-graph-and-research-audit.md)

---

## 1. Intent & Why

Cascade-QoS introduces **natural-language intent understanding** into multi-criteria QoS service selection via a **multi-tier cascade** (`Tier 0` semantic weight cache → `Tier 1` fast intent classifier → `Tier 2` LLM convex blender → deterministic MCDM). Unlike classical MCDM (AHP, TOPSIS, Weighted Sum) that requires users to supply numeric weights manually, Cascade-QoS accepts natural-language workload descriptions and guarantees that **every query receives a valid, bounded decision** through deterministic fallback and validation ("no query left untouched").

The goal of this design is to resolve the structural, statistical, and experimental gaps identified in the codebase and `graphify-out/GRAPH_REPORT.md` so that:
1. Every empirical claim holds on **truly unseen natural-language queries** without calibration-to-test leakage.
2. Theoretical guarantees (Conformal Risk Control) are **mathematically valid and binding**.
3. System performance is evaluated through a **comprehensive multi-dimensional regret framework** with a **defensible single headline result** (Pareto Hypervolume + SLA-constrained regret).
4. The codebase is unified, reproducible, and free of legacy/Stage 4 divergence.

---

## 2. Goals, Non-Goals, Anti-Goals & Constraints

### Goals
- **G1 (Zero Query Leakage):** Enforce strict query-disjoint train/calibration/test splits across an expanded NL query benchmark (`150–300+` queries), including out-of-convex-hull Hard tasks.
- **G2 (Valid & Binding CRC):** Compute Conformal Risk Control (CRC) over exchangeable query-level risk observations and use it to directly bind $\tau_{\text{write}}$ / $\tau_{\text{esc}}$.
- **G3 (Multi-Dimensional Regret + Single Headline Metric):** Measure Selection Quality, Cost, Latency SLA, Routing/Escalation, Cache Poisoning, Drift, Instability, Missingness, and MCDM Operator regrets, summarized via **Pareto Hypervolume** and **SLA-Constrained Minimum Regret**.
- **G4 (Strong Baselines & Generalization):** Compare against a supervised lightweight weight regressor, a non-decoupled `small-LLM -> large-LLM` cascade, and multiple Tier 2 LLMs / Tier 0 embedders, including a cost-matched operating point.
- **G5 (Unified Architecture & Reproducibility):** Route Stage 1–4 through `CascadeController`, fix Stage 4 bugs, and provide deterministic scripts for every paper table/figure (including `stage4_wsdream2_real_drift.csv` and `stage4_cloud_iaas_stability.csv`).
- **G6 (Clean Module Boundaries):** Split monolithic `protocols.py` (947 lines) and `tier2_llm.py` (1,112 lines) and clean up legacy QWS dead code.

### Non-Goals
- Replacing the core 3-tier intent-decoupled architecture with an end-to-end LLM listwise ranker.
- Using synthetic candidate pools (`is_synthetic_data=False` remains strictly enforced).

### Anti-Goals
- Summarizing multi-dimensional regrets solely with an arbitrary, ungrounded linear weight combination.
- Inflating CRC sample counts by repeating identical deterministic Tier 1 outputs across multiple candidate pools.
- Leaving paper CSVs in `results/runs/` without generating scripts in `experiments/`.

### Constraints
- Python `>= 3.13`, real Cloud IaaS (`instances.vantage.sh`) and WS-DREAM 2 datasets.
- Deterministic MCDM scoring outside the LLM (`weighted_sum`, `topsis`, `skyline_then_topsis`).
- **ADR-003 Narrative & Policy:** `allow_tier2_write_back = false` in all Stage 4 pipelines. Tier 0 is explicitly framed as **Tier 1 deduplication and latency reduction** (enforcing a zero-poisoning guarantee), *not* Tier 2 amortization.

---

## 3. Approaches Considered

1. **Approach A (Recommended): Full Research Hardening + Pareto Hypervolume & SLA-Constrained Regret**
   - Expands the query benchmark with query-disjoint splits, fixes query-level CRC, adds supervised & non-decoupled LLM baselines, summarizes multi-dimensional regrets via Pareto Hypervolume + SLA-constrained regret (plus 3-profile composite sensitivity), unifies `CascadeController`, and cleans up monoliths.
   - *Trade-off:* Requires generating/verifying `150–300+` queries and running a fresh Stage 4 evaluation pass, but directly eliminates every major reviewer objection (leakage, non-significant p-values, CRC validity, cost-accuracy dominance).
2. **Approach B (Rejected): Add Weighted Composite Regret Only on Existing 72 Queries**
   - Zero new API spend, but leaves query leakage, 1-bin calibration collapse, non-significant Wilcoxon p-values (`0.0689–0.1005`), and arbitrary cross-metric weights intact.
3. **Approach C (Rejected): Fine-Tuned End-to-End LLM Replacing the Cascade**
   - Loses the interpretability, deterministic MCDM invariance under pool drift, and zero-poisoning CRC guarantees that define Cascade-QoS's contribution.

---

## 4. Prioritized Decisions & Expected Effects

### P0 — Critical Validity & Research Novelty

1. **Decision P0.1: Query-Disjoint Benchmark Expansion (`150–300+` Queries + OOD Hard Tasks)**
   - *Change:* Expand `CLOUD_IAAS_TASKS` beyond the current 24 tasks + 48 paraphrases (72 strings). **[Our Call]** Partition strictly by **underlying task/intent family** (keeping all paraphrases of a task in the same split so Tier 0's `0.85` cosine evaluation is never leaked) into a **3-way split**: `Train` (for the supervised Ridge/MLP baseline and $\tau_{\text{esc}}$ CV), `Calibration` (for CRC / isotonic fitting), and `Held-Out Test` (for final evaluation). Set an explicit floor on **unique intent families** per split ($\ge 25$ `Train`, $\ge 50$ `Calibration` to keep finite-sample CRC feasible, and $\ge 50$ `Held-Out Test`) rather than inflating string count via paraphrases, and run **family-clustered** Wilcoxon tests. Place **Out-of-Convex-Hull Hard tasks** strictly in `Held-Out Test` as an OOD stress slice. Ground-truth weights for all expanded and OOD Hard tasks must be **human-authored / analytically derived from workload specs**, never generated or refined by any Tier 2 LLM. Fix a multi-seed arrival protocol (`5–10` shuffled stream seeds on `Held-Out Test`) and report **first-occurrence (cold)** and **repeat-paraphrase (warm)** regret/latency separately so Tier 0's hit-rate benefit is order-independent. Ensure `Tier2LLMCache` / `Tier1DecisionCache` never bridge splits.
   - *Effect:* Eliminates calibration-to-test leakage, prevents paraphrase clustering from inflating effective $N$, ensures mathematical feasibility for CRC, restores multi-bin calibration curves, and prevents LLM-circular ground truth.

2. **Decision P0.2: Query-Level Exchangeable CRC & Binding Thresholds**
   - *Change:* **[Our Call]** Define query-level loss $R_i \in [0, 1]$ as the **pool-averaged binary warm-poisoning / silent-mistake indicator** ($\mathbb{I}[\text{regret} > 0.01]$, matching `stage4_locked_params.json`'s `0.01` threshold) per **unique calibration query family** $i$, rather than treating `72 × 10 = 720` repeated rows as independent. Run **1D CRC directly on raw Tier 1 confidence scores** at **$\alpha = 0.05$ with $n \ge 50$ unique Calibration families** ($\frac{n}{n+1}\hat{R}_n(\tau) + \frac{1}{n+1} \le 0.05$, giving a base bound of $\frac{1}{51} \approx 0.0196$ and tolerating empirical errors without trivially collapsing $\tau_{\text{write}} \to 1.0$; keeping $\alpha = 0.01$ would require $n \ge 120$ unique Calibration families). Skipping isotonic regression for $\tau_{\text{write}}$ preserves exchangeability without splitting Calibration into `Cal-Fit`/`Cal-CRC` (if isotonic ECE/Brier is still reported, fit it on a separate `Cal-Fit` sub-split). Select $\tau_{\text{esc}}$ via cost-matched Pareto grid search strictly on **`Train` (via cross-validation)**—never `Held-Out Test` and separate from `Calibration`.
   - *Effect:* Satisfies CRC's finite-sample bound and exchangeability assumption without overfitting calibration scores or jointly overfitting $(\tau_{\text{esc}}, \tau_{\text{write}})$.

3. **Decision P0.3: Multi-Dimensional Regret Suite, Tail/Token Telemetry & Single Headline Formulation**
   - *Change:* Extend `src/cascade_qos/eval/metrics.py` to compute a unified regret vector per query/stream:
     - **Selection Quality Regret** (existing `regret()`),
     - **Cost Regret** ($\text{cost} - \text{cost}_{\text{oracle-tier}}$ in USD/1k, logged alongside exact `prompt_tokens`, `completion_tokens`, a dated pricing table, and Tier 2 escalation rate %),
     - **Latency SLA Regret** ($\max(0, L - L_{\text{SLA}})$, reporting **p50, p95, and p99** latency),
     - **Routing / Escalation Regret** (unnecessary Tier 2 cost when Tier 1 was already optimal) + **Cache Poisoning Regret** (warm regret delta caused by admitted Tier 1 errors),
     - **Drift Regret** (existing `cumulative_drift_regret()`),
     - **Instability & Missingness Regret** (regret variance under repeated runs and missing QoS attributes),
     - **MCDM Operator Regret** (regret gap vs. oracle MCDM operator on outlier-heavy pools).
   - *Single Headline Result & Statistical Rigor:* Report **Cost–Quality–Latency Pareto Hypervolume** using **locked, domain-grounded nadir reference bounds** fixed *before* Stage 4 runs (e.g., SLA latency cap, Tier-2-only cost, random-selection regret) so adding/removing baselines never shifts existing scores, plus **Minimum Selection Regret under Fixed Cost/Latency SLA** and a **3-Profile Normalized Composite Regret** (*Cost-First*, *Latency-Critical*, *Accuracy-First*). Apply **Holm-Bonferroni** correction to family-clustered Wilcoxon p-values and report paired median differences with 95% bootstrap CIs (or Cliff's delta). Add a **"No Query Left Untouched" Compliance Table** across all regimes (ID, OOD Hard, Missingness, Drift) reporting `% valid weight vectors`, `% deterministic fallback`, `max single-query regret`, and `p99 latency`.
   - *Effect:* Gives a single, immutable, reviewer-proof headline metric, guards against multiple-testing false positives, and backs up the core coverage claim quantitatively.

### P1 — Fairness, Baselines & Correctness

4. **Decision P1.1: Stronger Baselines & Cost-Matched Operating Point**
   - *Change:* Add (a) a supervised lightweight baseline (Ridge/MLP on `all-MiniLM-L6-v2` / `bge-small-en-v1.5` embeddings trained on the disjoint `Train` split), (b) a standard non-decoupled LLM cascade (`small LLM -> large LLM`) with **identical 6-check schema validation, retry budget, and end-to-end wall-clock latency accounting (not TTFT)**, and (c) multi-LLM (`2–3` Tier 2 models) and multi-embedder (`2+` embedders) sweeps in Stage 4. Tune a cost-matched $\tau_{\text{esc}}$ operating point matching `Full Decision` (`$0.05/1k`). **[Our Call]** Keep `DirectWeightReasoner` strictly convex in the primary `Mixed + LLM (Ours)` system (preserving 0.00% fallback), and add an unconstrained direct-regression ablation on OOD Hard tasks.
   - *Effect:* Demonstrates clear Pareto dominance over both supervised ML routers and fair, non-strawman LLM cascades at equal or lower cost, while quantifying the convex-hull trade-off on OOD queries.

5. **Decision P1.2: Fix Stage 4 Bugs & Activate MCDM Strategy Selection**
   - *Change:* Fix the `allow_tier2_write_back` violation in `run_stage4_cascade_test.py` paraphrase seeding (lines 446–458); apply consistent gating controls to local baselines (`margin_router_t0_t2`, `cascade_local_t1_t2`); replace hardcoded `+ 1.0`/`+ 0.8` ms with actual `score_pool()` timings. **[Our Call]** **Activate MCDM strategy routing** (`topsis` / `skyline_then_topsis` on outlier-heavy pools) rather than dropping `mcdm_strategy` tokens, compute lightweight `PoolPerception` (`outlier_fraction` / `conflict_score`) on the fast path, and anchor `regret()` to the **best-per-pool oracle utility** across `{weighted_sum, topsis, skyline_then_topsis}` (also reporting fixed `weighted_sum` oracle regret if they differ).
   - *Effect:* Ensures strict ADR-003 compliance, honest latency/poisoning comparisons, unambiguous oracle anchoring, and directly connects the NL cascade to classical MCDM operators (AHP/TOPSIS/Weighted Sum).

### P2 — Reproducibility & Systems Stress Tests

6. **Decision P2.1: Unify Execution Through `CascadeController` & Reconcile Missing Scripts**
   - *Change:* Refactor `run_stage4_tuning.py` and `run_stage4_cascade_test.py` to execute via `CascadeController` (with optional `Tier1DecisionCache` / `Tier2LLMCache` adapters), add `experiments/run_stage4_wsdream2_drift.py` and `experiments/run_stage4_stability.py` (resolving the `9003`/`9004` `global_fixed` identity anomaly), and cover Stage 1–4 + `stage_figures.py` in `tests/test_smoke.py`.
   - *Effect:* Ensures the tested code is the production architecture and every paper artifact is 100% reproducible.

7. **Decision P2.2: Wire In `scalability`, `missingness` (MCAR + Correlated), and `online_stream` in Stage 4**
   - *Change:* Run and report `scalability` (up to `2,507+` services, benchmarking Numba `skyline_then_topsis` and `SemanticIndex` scaling), `missingness` (`10%`, `25%` MCAR **plus one block/provider-correlated missingness slice** where an entire metric column drops for a subset of instances), and `online_stream` (non-stationary arrivals + cache TTL/eviction).
   - *Effect:* Validates production systems behavior beyond static 200-service pools and realistic correlated provider outages.

### P3 — Codebase & Graph Hygiene

8. **Decision P3.1: Split Monoliths & Archive Legacy QWS Runners**
   - *Change:* Split `src/cascade_qos/eval/protocols.py` (947 lines) into `stable.py`, `drift_eval.py`, and `stress.py`; split `src/cascade_qos/tiers/tier2_llm.py` (1,112 lines) into `backends.py`, `memory.py`, `reasoners.py`, and `tier2_cache.py`; archive legacy QWS-only scripts (`run_stable.py`, `run_sweep.py`, `figures.py`, `tables.py`) and prune unused `config.yaml` sections.
   - *Effect:* Resolves the low-cohesion monoliths (`0.07` / `0.05`) and config fragmentation flagged in `GRAPH_REPORT.md`.

---

## 5. Execution Order (Before Running Expanded Sweeps)

To avoid burning Tier 2 API budget twice and prevent drift between tuned and production code paths:
1. **Phase 1a (Code Unification & Bug Fixes — No Paid Sweeps):** Execute **P2.1** (`CascadeController` unification + deterministic drift/stability scripts + Stage 1–4 smoke tests) and **P1.2** (`allow_tier2_write_back` fix, consistent baseline gating, real `score_pool()` timings, MCDM strategy routing), and lock green `--dry-run` + `pytest -q` + golden CSV parity.
2. **Phase 1b (Zero-Behavior-Change Refactor):** Execute **P3.1** (splitting `protocols.py` and `tier2_llm.py` and archiving legacy QWS runners) as a pure structural refactor verified against the same `pytest -q` + golden CSV parity gate.
3. **Phase 2 (Metrics & Telemetry):** Implement **P0.3** (multi-dimensional regret, locked nadir Hypervolume, token/p95/p99 logging, Holm-Bonferroni + effect sizes, "No Query Left Untouched" compliance table) and **P2.2** (scalability, MCAR + correlated missingness, online stream).
4. **Phase 3 (Expanded Benchmark & Live Runs):** Construct **P0.1** (family-disjoint `Train`/`Cal`/`Test` + OOD Hard tasks with human-authored weights), run **P0.2** (query-level 1D CRC on raw scores at $\alpha = 0.05, n \ge 50$), and execute **P1.1** (baselines + multi-LLM/multi-embedder sweeps) once over the unified `CascadeController`.

---

## 6. What's Left to the Builder

- Exact phrasing and ground-truth weight annotation of the expanded `150–300+` queries and OOD Hard tasks (following the existing `CloudIaaSTask` schema, with the strict constraint that all ground-truth weights are **human-authored / analytically derived from workload specs**, never generated or refined by any Tier 2 LLM).
- Exact hyperparameter grid bounds for cost-matched $\tau_{\text{esc}}$ tuning and SLA thresholds ($L_{\text{SLA}}$, cost cap) for the Pareto/SLA summary.
- Internal module/helper naming when splitting `protocols.py` and `tier2_llm.py`, provided public imports in `cascade_qos` remain backward-compatible.
