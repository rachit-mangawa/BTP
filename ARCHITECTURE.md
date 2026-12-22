# Architecture

`cascade-qos` is built around one core separation: learned models infer *user intent weights* ($w \in \Delta^{d-1}$), while deterministic MCDM operators score and rank the *live candidate pool* ($S_t$). Keeping candidate scoring out of LLM prompts makes rankings reproducible, bounded in latency, and immune to service-ID staleness when provider QoS or pricing changes.

## Request Flow

```mermaid
flowchart LR
    Q["Query q + Live Pool S_t"] --> E["all-MiniLM-L6-v2 Embedder"]
    E --> T0{"Tier 0: SemanticIndex\ncos >= 0.85"}
    T0 -- "Hit: cached w_k" --> MCDM["Deterministic MCDM\nPoolPerception + score_pool\n(weighted_sum | topsis | skyline_then_topsis)"]
    T0 -- "Miss" --> T1["Tier 1: GeminiDecisionModel\nChoice mode over 7 archetypes"]
    T1 --> G1{"c_1 >= tau_esc (0.60)?"}
    G1 -- "Yes" --> G2{"c_1 >= tau_write (0.70)?"}
    G2 -- "Yes" --> WB["Admit (e, w_1) to Tier 0"]
    G2 -- "No" --> MCDM
    WB --> MCDM
    G1 -- "No (escalate)" --> T2["Tier 2: ConvexBlender\nArchetype convex mix"]
    T2 --> VAL["6-Check Schema Validator\nJSON, strategy, keys, simplex, max w_j <= theta(d)"]
    VAL -- "Valid / Fallback to w_1" --> MCDM
    MCDM --> OUT["Selected Service s*"]
```

## Module Boundaries

### Core Package (`cascade_qos/`)

- **`types.py`**: Core immutable/structured contracts (`CandidatePool`, `CascadeDecision`, `PoolPerception`, `System1Model`) and canonical attribute lists (`CLOUD_IAAS_ATTRIBUTE_COLUMNS`, `WSDREAM_ATTRIBUTE_COLUMNS`).
- **`config.py`**: Typed dataclasses (`AppConfig`, `CascadeConfig`, `LLMConfig`, `RateLimitConfig`, `EvalConfig`, `DriftConfig`) loaded from `config.yaml`.
- **`data/`**: Dataset ingestion (`cloud_iaas.py`, `wsdream.py`, `qws.py`), benefit-oriented normalization (`preprocessing.py`), and family-disjoint 3-way splits (`cloud_iaas_splits.py`, `tasks.py`). Every loader verifies `is_synthetic_data=False`.
- **`tiers/`**:
  - `tier0_index.py`: SQLite-backed `SemanticIndex` (`SentenceTransformerEmbedder`) and `ExactHashIndex` baseline.
  - `tier1_gemini_decision.py` / `tier1_local_embed.py` / `tier1_laya.py` / `tier1_supervised.py`: Tier 1 intent classifiers, `SupervisedWeightRegressor`, `NonDecoupledLLMCascade`, and `tier1_cache.py` response cache.
  - `backends.py`, `memory.py`, `reasoners.py`, `tier2_cache.py`: `AgentController`, `DirectWeightReasoner`, `MemoryStore`, `Tier2LLMCache`, and multi-provider backends.
  - `validation.py`: Deterministic 6-check validator enforcing valid JSON, allowed MCDM strategy, known attribute keys, non-negative weights, simplex normalization, and concentration cap `theta(d)`.
  - `cascade.py`: `CascadeController` (`decide` and `decide_with_caches`) orchestrating Tier 0, Tier 1, Tier 2, validation, `PoolPerception` MCDM routing, and dispatch.
  - `rate_limit.py`: Thread-safe `RateLimiter` and exponential backoff for API calls.
- **`mcdm/`**: `weighted_sum.py`, `topsis.py`, Numba-accelerated `skyline.py`, and `dispatch.py` (`score_pool`).
- **`eval/`**: 8D regret suite, locked-nadir `pareto_hypervolume`, raw-score `crc_threshold_raw`, `best_per_pool_oracle_utility`, Holm-Bonferroni, Cliff's delta, `build_no_query_untouched_table` (`metrics.py`), `stable.py`, `drift_eval.py`, `stress.py`, and `drift.py`.
- **`analysis/`**: Publication figures (`stage_figures.py` CLI/re-export entrypoint, `stage_plots.py`, `paper_figures.py`, `figures.py`) and CSV/LaTeX table generators (`paper_tables.py`, `tables.py`).

### Executables, Data, and Outputs

- **`scripts/`**: Stage 1–4 pipeline runners (`00_prepare_data.py`–`08_eval_stability.py`) and shared Stage 4 helpers (`_stage4_common.py`, `_dry_run.py`).
- **`tests/`**: 8 focused offline unit, integration, and `--dry-run` smoke modules (`test_data`, `test_mcdm`, `test_tiers`, `test_cascade`, `test_eval`, `test_stress_and_drift`, `test_figures`, `test_smoke`).
- **`data/` & `results/`**: CCDS-aligned raw/interim/processed/external data stages and run logs, caches, tables, and figures.

## Architecture Decision Records

See [docs/DECISIONS.md](docs/DECISIONS.md) for `ADR-005`–`ADR-008` (family-disjoint 3-way split & OOD Hard slice, raw-score 1D CRC at $\alpha=0.05$, locked-nadir Pareto Hypervolume & 8D regret, and `CascadeController` unification + MCDM routing).

### ADR-001: Cache Intent Weights Instead of Service Identifiers

- **Status:** Accepted
- **Context:** Standard semantic caches (such as GPTCache) store final model outputs. In cloud service selection, caching a `service_id` returns stale or degraded instances whenever provider latency, throughput, or spot pricing shifts between slices.
- **Decision:** Store `(embedding, w_k)` pairs in Tier 0 (`SemanticIndex`) and re-evaluate `w_k` against the live pool `S_t` on every cache hit.
- **Alternatives Considered:** Caching `service_id` directly (rejected: incurs unbounded regret under QoS drift) or periodic cache invalidation (rejected: adds adaptation lag and cold misses).
- **Consequences:** Tier 0 hits run in ~12 ms locally while remaining invariant to pool drift (`r(w_hat, S_t) <= 2 * eps` when `||w_hat - w*||_1 <= eps`).

### ADR-002: Decouple Serving Escalation from Cache Write-Back with Isotonic Calibration and CRC

- **Status:** Accepted
- **Context:** In Stage 3, writing every accepted Tier 1 prediction into Tier 0 caused 2.15% overall warm cache poisoning (5.19% on Hard tasks across all pools, 6.46% on held-out Hard warm hits) because borderline Tier 1 predictions near the escalation boundary propagated errors to future paraphrased hits.
- **Decision:** Separate `tau_esc` (`0.60`, whether to serve Tier 1 without calling Tier 2) from `tau_write` (`0.70`, whether to admit the Tier 1 vector into Tier 0), calibrated via isotonic regression and bounded by Conformal Risk Control (`tau_write^CRC = 0.595` at `alpha = 0.01`).
- **Alternatives Considered:** Single shared threshold (rejected: forces a choice between excessive Tier 2 cost or cache poisoning) or removing Tier 0 write-back entirely (rejected: loses warm-stream amortization).
- **Consequences:** Borderline queries (`0.60 <= c_1 < 0.70`) are served fast without Tier 2 latency while being blocked from polluting Tier 0, reducing held-out warm cache poisoning to `0.00%`.

### ADR-003: Constrain Tier 2 to Archetype Convex Blending and Disable Tier 2 Write-Back

- **Status:** Accepted
- **Context:** Unconstrained LLM weight regression over 7 attributes can over-concentrate on a single attribute or emit malformed schemas, and bespoke Hard-task weight blends do not generalize well across distinct compound tasks in Tier 0.
- **Decision:** Prompt Tier 2 as a `ConvexBlender` over the 7 domain archetypes, validate outputs through the 6-check deterministic gate in `validation.py` (falling back to Tier 1 weights `w_1` on violation), and set `allow_tier2_write_back = false` in Stage 4.
- **Alternatives Considered:** Direct LLM candidate ranking (rejected: mixes semantic parsing with arithmetic and fails context-window scaling) or caching Tier 2 blends (rejected: risks cross-task Hard poisoning).
- **Consequences:** Observed fallback rate is `0.00%` (`0 / 1,920` queries across all LLM-backed configurations in `results/runs/stage4_summary.json`).

### ADR-004: Execute MCDM Ranking Deterministically Outside the LLM

- **Status:** Accepted
- **Context:** Candidate pools contain 200 instances with 7 continuous QoS attributes per query. Passing raw tables into an LLM increases token cost, latency, and ranking non-determinism.
- **Decision:** Normalize cost attributes (`on_demand_usd_hr`, `spot_usd_hr`, `response_time`) into benefit-oriented `[0, 1]` vectors per pool and execute `weighted_sum`, `topsis`, or `skyline_then_topsis` in Python/Numba.
- **Alternatives Considered:** End-to-end LLM listwise reranking (rejected: high cost and latency, non-deterministic under pool updates).
- **Consequences:** Scoring 200 candidates adds sub-millisecond overhead and supports exact `0.0%` disagreement checks across repeated prompts.

## Testing & Verification Protocol

1. **Offline Unit & Integration Suite:** Run `uv run pytest -q` (55 tests covering data splits, MCDM operators, Tier 0–2 validation, `CascadeController`, 8D regret/CRC metrics, stress/drift, and figure generation).
2. **Dry-Run Pipeline Smoke Checks:** Scripts in `scripts/` support `--dry-run` to validate end-to-end execution without external API calls.
3. **CI Hygiene Checks:** `.github/workflows/ci.yml` verifies no API keys or local machine paths are committed in tracked files before running `pytest`.

## Operational Notes

- **Synthetic Data Guard:** `build_paper_artifacts()` and all data loaders raise `RuntimeError` if any row has `is_synthetic_data=True`.
- **SQLite Thread Safety:** `SemanticIndex` uses a SQLite backend with thread-safe connection handling (`tier0_index.py`) and `CascadeController` guards Tier 2 calls with `_tier2_lock`.
