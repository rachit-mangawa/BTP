# Cascade-QoS

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)
![Package Manager: uv](https://img.shields.io/badge/uv-managed-blueviolet.svg)
![Tests: pytest](https://img.shields.io/badge/tests-55%20passed-brightgreen.svg)

`cascade-qos` is a three-tier, intent-decoupled cascading framework for QoS-aware cloud and web-service selection. It separates natural-language intent inference (mapping workload descriptions to normalized QoS weight vectors $w \in \Delta^{d-1}$) from deterministic multi-criteria decision-making (MCDM) over live candidate pools.

## Abstract

Standard semantic caches and end-to-end LLM rerankers couple user intent to specific service identifiers or raw candidate tables, causing unbounded regret under QoS drift and high token/latency overhead. `cascade-qos` routes queries through a local embedding cache (Tier 0), a fast archetype classifier (Tier 1), and a constrained convex-blending reasoner (Tier 2) gated by Conformal Risk Control (CRC), while executing deterministic MCDM (`weighted_sum`, `topsis`, `skyline_then_topsis`) outside the LLM over live pools.

## Repository Structure

Following the Cookiecutter Data Science (CCDS) and Python ML research layout:

```text
.
├── .github/workflows/          # CI checks (secrets/path hygiene, pytest suite)
├── config.yaml                 # Default cascade, LLM, rate-limit, and evaluation settings
├── pyproject.toml              # Package metadata (cascade-qos 0.2.0), CLI entrypoints, pytest config
├── README.md                   # Project overview, setup, and reproduction guide
├── ARCHITECTURE.md             # System design, request flow, module boundaries, ADRs 001-004
├── data/                       # Datasets (raw/processed files gitignored; see data/README.md)
│   ├── raw/                    # Immutable original datasets (cloud_iaas, wsdream2, qws)
│   ├── interim/                # Intermediate preprocessing artifacts
│   ├── processed/              # Canonical normalized datasets (parquet/csv/manifest)
│   ├── external/               # External reference datasets
│   └── README.md               # Dataset sources and preparation instructions
├── cascade_qos/                # Core importable Python package
│   ├── config.py               # YAML config dataclasses and loader
│   ├── types.py                # CandidatePool, CascadeDecision, and domain attribute constants
│   ├── data/                   # Cloud IaaS, WS-DREAM 2, QWS loaders and family-disjoint splits
│   ├── tiers/                  # Tier 0 SemanticIndex, Tier 1 classifiers, Tier 2 reasoners, validator, CascadeController
│   ├── mcdm/                   # weighted_sum, topsis, skyline (Numba-accelerated), and dispatcher
│   ├── eval/                   # 8D regret, Pareto Hypervolume, raw-score CRC, drift, and stress protocols
│   └── analysis/               # Publication figures (`stage_figures.py`, `paper_figures.py`) and LaTeX tables
├── scripts/                    # Executable pipeline and evaluation runners
│   ├── 00_prepare_data.py      # Download and normalize datasets into data/processed/
│   ├── 01_local_baselines.py   # Stage 1: local embedding and MCDM gate baselines
│   ├── 02_tier1_classifier.py  # Stage 2: standalone Tier 1 classifier
│   ├── 03_ungated_cache.py     # Stage 3: Tier 0 + Tier 1 un-gated write-back
│   ├── 04_calibrate_crc.py     # Stage 4: 5-fold Train-CV & raw-score 1D CRC calibration
│   ├── 05_eval_cascade.py      # Stage 4: 50-family held-out test (incl. OOD Hard) & baselines
│   ├── 06_eval_stress.py       # Scalability, MCAR + correlated missingness, online stream stress
│   ├── 07_eval_drift.py        # WS-DREAM 2 real-data drift evaluation
│   └── 08_eval_stability.py    # Repeated-prompt stability evaluation
├── tests/                      # 8 focused test modules + conftest.py (55 offline tests)
├── results/                    # Generated run logs, caches, tables, and figures (see results/README.md)
│   ├── runs/                   # Per-query CSVs, locked calibration JSONs, summaries
│   ├── cache/                  # Persistent Tier 2 LLM response cache
│   ├── tables/paper/           # CSV, LaTeX tables, and Wilcoxon significance JSON
│   └── figures/paper/          # Generated 300 DPI PNG/PDF paper figures
└── docs/                       # Implementation guide, runbook, and ADRs 005-008
```

## Getting Started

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
   Fill in `GEMINI_API_KEY`, `GROQ_API_KEY`, or other provider keys needed for Tier 1/Tier 2 LLM calls. Local Tier 0 embeddings (`all-MiniLM-L6-v2`), unit tests, and `--dry-run` checks require no API keys.
4. **Prepare datasets:**
   ```bash
   uv run python scripts/00_prepare_data.py
   ```
   See [data/README.md](data/README.md) for dataset layout details.
5. **Run the test suite:**
   ```bash
   uv run pytest -q
   ```

## Reproducing Experiments & Commands

All runner scripts in `scripts/` accept `--config path/to/config.yaml` (default: [config.yaml](config.yaml)) and support `--dry-run` for offline verification.

| Command | Purpose |
|---------|---------|
| `uv run pytest -q` | Run full unit, integration, and `--dry-run` smoke suite (`tests/`, 54 tests) |
| `uv run python scripts/run_smoke.py` | **One-click smoke check:** preflight (`00 --verify-only`, `pytest`) + isolated `--dry-run` Stage 4 pipeline in `results/smoke/` |
| `uv run python scripts/run_all.py` | **One-click full pipeline:** preflight (`config`, `.env`, `pytest`) + `00`–`08` + `stage_figures` in order |
| `uv run python scripts/00_prepare_data.py` | Download and normalize Cloud IaaS, WS-DREAM 2, and QWS datasets |
| `uv run python scripts/01_local_baselines.py` | Evaluate local embedding and MCDM gate baselines (Stage 1) |
| `uv run python scripts/02_tier1_classifier.py` | Evaluate standalone Tier 1 `gemini-decision-1` (Stage 2) |
| `uv run python scripts/03_ungated_cache.py` | Evaluate Tier 0 + Tier 1 with un-gated write-back (Stage 3) |
| `uv run python scripts/04_calibrate_crc.py` | Run 5-fold `Train`-CV (`tau_t1_star`, `tau_t1_cost_matched`) and raw-score 1D CRC ($\alpha=0.05$) on 50 Cal families |
| `uv run python scripts/05_eval_cascade.py` | Run 50-family held-out test (incl. 20 OOD Hard tasks), multi-seed cold/warm stream, and baselines |
| `uv run python scripts/06_eval_stress.py` | Run scalability, MCAR + correlated missingness, and online stream stress suites |
| `uv run python scripts/07_eval_drift.py` | Run WS-DREAM 2 real-data drift evaluation |
| `uv run python scripts/08_eval_stability.py` | Run repeated-prompt stability evaluation |
| `uv run cascade-qos-figures` | Regenerate Stage 1-4 figures (`fig1`-`fig8`) and LaTeX tables (`table1`-`table6`) from `results/runs/` |

## Stage 4 Calibration & Research Design

- **Family-disjoint 3-way split (`CLOUD_IAAS_SPLITS`):** `25` Train / `50` Calibration / `50` Held-Out Test unique intent families (`375` total strings, including `20` LP-verified OOD Hard tasks strictly in Test).
- **Raw-score 1D CRC ($\alpha = 0.05$):** Computes pool-averaged binary risk ($\mathbb{I}[\text{regret} > 0.01]$) per unique Calibration family to bind `tau_write_crc_alpha_005`; `tau_t1_star` ($\tau_{\text{esc}}$) and `tau_t1_cost_matched` are tuned strictly on `Train` via 5-fold CV.
- **ADR-003 (`allow_tier2_write_back = false`):** Tier 0 acts strictly as Tier 1 deduplication and latency reduction (zero-poisoning guarantee).

All held-out datasets and exported run logs enforce `is_synthetic_data=False`.

## Documentation & Architecture

- [ARCHITECTURE.md](ARCHITECTURE.md): Request flow, module boundaries, verification protocol, and `ADR-001`–`ADR-004`.
- [docs/DECISIONS.md](docs/DECISIONS.md): Architecture Decision Records `ADR-005`–`ADR-008`.
- [docs/IMPLEMENTATION_AND_REQUIREMENTS.md](docs/IMPLEMENTATION_AND_REQUIREMENTS.md): Full system requirements, runbook, and module breakdown.
- [data/README.md](data/README.md) & [results/README.md](results/README.md): Data pipeline stages and output artifact conventions.
