# Cascade-QoS

`cascade-qos` is a three-tier, intent-decoupled cascading framework for QoS-aware cloud and web-service selection. It separates natural-language intent inference (mapping workload descriptions to normalized QoS weight vectors) from deterministic multi-criteria decision-making (MCDM) over live candidate pools.

## Quick Start

1. **Prerequisites:** Python `>= 3.13` (see [pyproject.toml](pyproject.toml)).
2. **Install dependencies:**
   ```bash
   uv sync
   # or: pip install -e .
   ```
3. **Configure API keys:**
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY`, `GROQ_API_KEY`, or other provider keys needed for Tier 1/Tier 2 LLM calls. Local Tier 0 embeddings (`all-MiniLM-L6-v2`) and offline artifact generation require no API keys.
4. **Run the test suite:**
   ```bash
   pytest -q
   ```

## Commands

| Command | Purpose |
|---------|---------|
| `uv run pytest -q` | Run full unit, integration, and `--dry-run` smoke suite (`tests/`, 55 tests) |
| `uv run python experiments/prepare_data.py` | Download and normalize Cloud IaaS, WS-DREAM 2, and QWS datasets |
| `uv run python experiments/run_stage1_diagnostics.py` | Evaluate local embedding and MCDM gate baselines (Stage 1) |
| `uv run python experiments/run_stage2_decision_only.py` | Evaluate standalone Tier 1 `gemini-decision-1` (Stage 2) |
| `uv run python experiments/run_stage3_indexer_decision.py` | Evaluate Tier 0 + Tier 1 with un-gated write-back (Stage 3) |
| `uv run python experiments/run_stage4_tuning.py` | Run 5-fold `Train`-CV (`tau_t1_star`, `tau_t1_cost_matched`) and raw-score 1D CRC ($\alpha=0.05$) on 50 Cal families |
| `uv run python experiments/run_stage4_cascade_test.py` | Run 50-family held-out test (incl. 20 OOD Hard tasks), multi-seed cold/warm stream, and baselines |
| `uv run python experiments/run_stage4_stress.py` | Run scalability, MCAR + correlated missingness, and online stream stress suites |
| `uv run python experiments/run_stage4_wsdream2_drift.py` | Run WS-DREAM 2 real-data drift evaluation |
| `uv run python experiments/run_stage4_stability.py` | Run repeated-prompt stability evaluation |
| `uv run python -m cascade_qos.analysis.stage_figures` | Regenerate Stage 1-4 figures (`fig1`-`fig8`) and LaTeX tables (`table1`-`table6`) from `results/runs/` |

All experiment scripts accept `--config path/to/config.yaml` (default: [config.yaml](config.yaml)).

## Project Layout

```text
.
├── config.yaml                 # Default cascade, LLM, rate-limit, and evaluation settings
├── pyproject.toml              # Package metadata (cascade-qos 0.2.0) and pytest config
├── src/cascade_qos/
│   ├── config.py               # YAML config dataclasses and loader
│   ├── types.py                # CandidatePool, CascadeDecision, and domain attribute constants
│   ├── data/                   # Real Cloud IaaS, WS-DREAM 2, QWS loaders and family-disjoint splits (`cloud_iaas_splits.py`, `tasks.py`)
│   ├── tiers/                  # Tier 0 SemanticIndex, Tier 1 & supervised/non-decoupled baselines, split Tier 2 modules (`backends.py`, `memory.py`, `reasoners.py`, `tier2_cache.py`), validator, `CascadeController`
│   ├── mcdm/                   # weighted_sum, topsis, skyline (Numba-accelerated), and dispatcher
│   ├── eval/                   # 8D regret, Pareto Hypervolume, raw-score CRC (`metrics.py`), `stable.py`, `drift_eval.py`, `stress.py`
│   └── analysis/               # Publication figures (`stage_figures.py`, `stage_plots.py`, `paper_figures.py`, `figures.py`) and LaTeX tables (`paper_tables.py`, `tables.py`)
├── experiments/                # Stage 1-4 runners, shared Stage 4 helpers (`_stage4_common.py`), stress/drift/stability scripts, data prep, `legacy/`
├── tests/                      # 8 focused test modules (`test_data`, `test_mcdm`, `test_tiers`, `test_cascade`, `test_eval`, `test_stress_and_drift`, `test_figures`, `test_smoke`)
├── docs/                       # Implementation guide, requirements, runbook, research audit, specs, plans, and ADRs 005-008
├── results/
│   ├── runs/                   # Per-query CSVs, locked calibration JSONs, summaries
│   ├── tables/paper/           # CSV, LaTeX tables, and Wilcoxon significance JSON
│   └── figures/paper/          # Generated 300 DPI PNG/PDF paper figures
└── btp/                        # Overleaf-synced LaTeX manuscript (main.tex) and assets
```

## Stage 4 Calibration & Research Design

- **Family-disjoint 3-way split (`CLOUD_IAAS_SPLITS`):** `25` Train / `50` Calibration / `50` Held-Out Test unique intent families (`375` total strings, including `20` LP-verified OOD Hard tasks strictly in Test).
- **Raw-score 1D CRC ($\alpha = 0.05$):** Computes pool-averaged binary risk ($\mathbb{I}[\text{regret} > 0.01]$) per unique Calibration family to bind `tau_write_crc_alpha_005`; `tau_t1_star` ($\tau_{\text{esc}}$) and `tau_t1_cost_matched` are tuned strictly on `Train` via 5-fold CV.
- **ADR-003 (`allow_tier2_write_back = false`):** Tier 0 acts strictly as Tier 1 deduplication and latency reduction (zero-poisoning guarantee).

All held-out datasets and exported run logs enforce `is_synthetic_data=False`.

## Documentation & Architecture

- [docs/IMPLEMENTATION_AND_REQUIREMENTS.md](docs/IMPLEMENTATION_AND_REQUIREMENTS.md): Full system requirements, runbook, and module breakdown.
- [docs/DECISIONS.md](docs/DECISIONS.md): Architecture Decision Records `ADR-005`–`ADR-008`.
- [ARCHITECTURE.md](ARCHITECTURE.md): Request flow, module boundaries, and `ADR-001`–`ADR-004`.
