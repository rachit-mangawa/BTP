# Architecture Decision Records (Research-Grade Hardening)

Continues `ADR-001`–`ADR-004` from [ARCHITECTURE.md](../ARCHITECTURE.md).

---

## ADR-005: Family-Disjoint 3-Way Split and Human-Authored OOD Hard Slice

- **Status:** Accepted
- **Date:** 2026-12-20
- **Context:** The original benchmark contained 24 tasks + 48 paraphrases (72 unique strings) split only by candidate pool (`7000..7009` vs. `7010..7029`), causing Tier 1/Tier 2 caches to reuse the exact same query outputs between calibration and test. Additionally, splitting by individual paraphrase string would leak near-duplicates across Tier 0's `0.85` cosine gate.
- **Decision:** Partition `CLOUD_IAAS_SPLITS` strictly by `family_id` into `Train` (`25` families), `Calibration` (`50` families), and `Held-Out Test` (`50` families), with 3 strings per family (`375` strings total). Place `20` out-of-convex-hull OOD Hard tasks (`is_ood=True`) strictly in `Held-Out Test`, with all ground-truth weights analytically derived from workload specs (never LLM-generated).
- **Alternatives Considered:** Pool-only splitting (rejected: query-level data leakage) or string-level splitting (rejected: paraphrase leakage across Tier 0).
- **Consequences:** Restores multi-bin held-out calibration curves, enables family-clustered Wilcoxon significance testing without pseudo-replication, and isolates OOD convex-hull behavior.

---

## ADR-006: Query-Level Raw-Score 1D CRC at $\alpha = 0.05$ with `Train`-CV $\tau_{\text{esc}}$

- **Status:** Accepted
- **Date:** 2026-12-20
- **Context:** Finite-sample CRC requires $\frac{n}{n+1}\hat{R}_n(\tau) + \frac{1}{n+1} \le \alpha$ over exchangeable observations. Repeating 72 queries across 10 pools (`n = 720`) violated exchangeability, and using $\alpha = 0.01$ with $n < 99$ unique families is mathematically infeasible ($\frac{1}{n+1} > 0.01$). Fitting isotonic calibration and CRC on the same split also breaks exchangeability.
- **Decision:** Compute pool-averaged binary warm-poisoning risk ($\mathbb{I}[\text{regret} > 0.01]$) per unique Calibration family ($n = 50$) and run 1D CRC directly on **raw** Tier 1 confidence scores at $\alpha = 0.05$ (base bound $\frac{1}{51} \approx 0.0196$). Tune $\tau_{\text{esc}}$ and $\tau_{\text{t1\_cost\_matched}}$ strictly on `Train` via 5-fold CV.
- **Alternatives Considered:** 2D Learn-Then-Test (rejected: lower sample efficiency) or scaling Calibration to $n \ge 120$ families for $\alpha = 0.01$ (deferred: higher authoring/API cost).
- **Consequences:** Preserves exchangeability, yields non-trivial binding $\tau_{\text{write}}$, and separates $\tau_{\text{esc}}$ tuning from CRC calibration.

---

## ADR-007: Locked-Nadir 3D Pareto Hypervolume and Multi-Dimensional Regret Suite

- **Status:** Accepted
- **Date:** 2026-12-20
- **Context:** Summarizing quality, cost, and latency into a single arbitrary linear weight vector invites reviewer pushback, while computing Pareto Hypervolume from the worst observed baseline causes scores to shift whenever baselines are added or removed.
- **Decision:** Compute an 8D regret vector (`compute_regret_vector`) and summarize system trade-offs using **locked-nadir 3D Pareto Hypervolume** (`DEFAULT_LOCKED_NADIR = (0.10, 0.30, 1000.0)` over mean regret, USD/1k, and `p95` ms) plus SLA-constrained minimum regret, paired with 3 canonical composite sensitivity profiles (`cost_first`, `latency_critical`, `accuracy_first`), Holm-Bonferroni correction, Cliff's delta, and a "No Query Left Untouched" compliance table.
- **Alternatives Considered:** Single ungrounded weighted composite score (rejected) or dynamic nadir bounds (rejected: non-monotonic across baseline changes).
- **Consequences:** Produces an immutable headline metric and guards against multiple-testing false positives.

---

## ADR-008: Unify Stage 4 Execution Through `CascadeController` and Activate MCDM Routing

- **Status:** Accepted
- **Date:** 2026-12-20
- **Context:** Stage 4 scripts previously bypassed `CascadeController` with inline routing loops, hardcoded `strategy_override="weighted_sum"`, and had no generating scripts for `stage4_wsdream2_real_drift.csv` or `stage4_cloud_iaas_stability.csv`.
- **Decision:** Route all Stage 4 runners through `CascadeController.decide_with_caches`, activate `PoolPerception`-based routing (`weighted_sum`, `topsis`, `skyline_then_topsis`), evaluate `best_per_pool_oracle_utility` under one common ground-truth utility scale, and add deterministic drift/stability/stress scripts.
- **Alternatives Considered:** Removing `mcdm_strategy` from prompts (rejected: weakens the connection to classical MCDM operators).
- **Consequences:** Tested code equals production architecture, `mcdm_operator_regret` is measurable, and all Stage 4 artifacts are reproducible from `experiments/`.
