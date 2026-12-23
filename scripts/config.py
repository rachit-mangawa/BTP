"""Typed configuration loader for scripts."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


def load_dotenv(path: Path | str = ".env") -> None:
    p = Path(path)
    if not p.is_file():
        return
    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "nvidia_nim"
    model: str = "meta/llama-3.3-70b-instruct"
    base_url: Optional[str] = "https://integrate.api.nvidia.com/v1"
    api_key_env: str = "NVIDIA_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1000
    timeout_s: float = 120.0
    api_key: Optional[str] = None
    host: Optional[str] = None
    fixed_response: Optional[str] = None
    rpm_limit: Optional[int] = None
    enable_thinking: bool = False
    fallback_chain: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class CascadeConfig:
    tier1_backend: str = "gemini_decision"
    tier1_provider: str = "nvidia_nim"
    tier1_model: str = "nvidia/nemotron-3.5-decision-8b"
    tier1_base_url: Optional[str] = "https://integrate.api.nvidia.com/v1"
    tier1_api_key_env: str = "NVIDIA_API_KEY"
    tier1_temperature: float = 0.0
    tier1_max_tokens: int = 512
    tier1_timeout_s: float = 60.0
    embedder_model: str = "all-MiniLM-L6-v2"
    ablation_embedder_models: List[str] = field(
        default_factory=lambda: ["all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"]
    )
    similarity_threshold: float = 0.85
    confidence_threshold: float = 0.70
    write_back_confidence_threshold: float = 0.80
    confidence_agg: str = "mean"
    write_back_tier1: bool = True
    allow_tier2_write_back: bool = False
    gemini_decision_model: str = "gemini-decision-1"
    gemini_decision_api_version: str = "v1beta"
    gemini_decision_api_key_env: str = "GEMINI_API_KEY"
    gemini_decision_mode: str = "choice"
    gemini_decision_score_levels: int = 5
    laya_model_id: str = "convaiinnovations/laya"
    qos_archetypes: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class RateLimitConfig:
    tier1_min_interval_s: float = 0.35
    tier2_min_interval_s: float = 1.8
    max_retries: int = 5
    backoff_base_s: float = 2.0
    backoff_max_s: float = 60.0


@dataclass(frozen=True)
class PathsConfig:
    data_dir: str = "data"
    memory_path: str = "memory_store/agent_memory.jsonl"
    wsdream_memory_path: str = "memory_store/agent_memory_wsdream.jsonl"
    cloud_iaas_memory_path: str = "memory_store/agent_memory_cloud_iaas.jsonl"
    cache_dir: str = "results/cache"
    t1_cache_path: str = "results/cache/tier1_decision_cache.jsonl"
    t2_cache_path: str = "results/cache/tier2_llm_cache.jsonl"
    locked_params_path: str = "results/runs/locked_params.json"
    runs_dir: str = "results/runs"
    tables_dir: str = "results/tables"
    figures_dir: str = "results/figures"
    smoke_dir: str = "results/smoke"


@dataclass(frozen=True)
class CalibrationConfig:
    n_pools: int = 10
    dry_run_n_pools: int = 2
    seed_offset: int = 0
    tau_esc_grid: List[float] = field(
        default_factory=lambda: [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    )
    dry_run_tau_esc_grid: List[float] = field(default_factory=lambda: [0.60, 0.80])
    cost_matched_tau_extra: List[float] = field(default_factory=lambda: [0.35, 0.40, 0.45])
    dry_run_cost_matched_grid: List[float] = field(default_factory=lambda: [0.40, 0.50, 0.60, 0.80])
    tau_write_grid: List[float] = field(
        default_factory=lambda: [0.70, 0.75, 0.80, 0.85, 0.90]
    )
    dry_run_tau_write_grid: List[float] = field(default_factory=lambda: [0.70, 0.85])
    tau_t0_grid: List[float] = field(default_factory=lambda: [0.80, 0.85, 0.90, 0.93])
    tau_margin_grid: List[float] = field(
        default_factory=lambda: [0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20]
    )
    policies: List[str] = field(default_factory=lambda: ["ungated", "gated"])
    crc_alphas: List[float] = field(default_factory=lambda: [0.01, 0.02, 0.05])
    crc_primary_alpha: float = 0.05
    max_write_back_poison_rate: float = 0.01
    max_t2_escalation_rate: float = 0.05
    local_margin_threshold: float = 0.12


@dataclass(frozen=True)
class EvalConfig:
    n_pools: int = 30
    test_n_pools: int = 20
    test_seed_offset: int = 10
    dry_run_n_pools: int = 2
    n_stream_seeds: int = 5
    pool_size: int = 20
    n_passes: int = 2
    seed: int = 1000
    stream_seed_offset: int = 1000
    top1_hit_regret_tol: float = 1e-9
    write_back_poison_regret_threshold: float = 0.01
    silent_mistake_regret_threshold: float = 0.05
    include_paraphrased_warm: bool = True
    paraphrases_per_task: int = 2
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 42

    @property
    def base_seed(self) -> int:
        return self.seed


@dataclass(frozen=True)
class DriftConfig:
    n_trials: int = 10
    dry_run_n_trials: int = 2
    pool_size: int = 20
    drift_rounds: int = 20
    dry_run_rounds: int = 6
    degrade_start_round: int = 8
    static_reevaluation_period: int = 1
    degradation_profile: str = "sudden"
    degradation_profiles: List[str] = field(
        default_factory=lambda: ["sudden", "gradual", "sudden_then_recover"]
    )
    degradation_magnitude: float = 0.75
    seed: int = 5000

    @property
    def n_rounds(self) -> int:
        return self.drift_rounds

    @property
    def base_seed(self) -> int:
        return self.seed


@dataclass(frozen=True)
class StabilityConfig:
    stability_repeats: int = 5
    dry_run_repeats: int = 2
    n_tasks: int = 6
    pool_size: int = 25
    seed: int = 1000
    stability_temperatures: List[float] = field(default_factory=lambda: [0.0, 0.7])


@dataclass(frozen=True)
class ScalabilityConfig:
    pool_sizes: List[int] = field(default_factory=lambda: [25, 100, 500, 2507])
    n_repeats: int = 3
    dry_run_n_repeats: int = 1
    seed: int = 2000


@dataclass(frozen=True)
class MissingnessConfig:
    fractions: List[float] = field(default_factory=lambda: [0.0, 0.10, 0.25])
    imputation_strategy: str = "column_mean"
    n_pools: int = 5
    dry_run_n_pools: int = 2
    pool_size: int = 20
    seed: int = 3000


@dataclass(frozen=True)
class OnlineStreamConfig:
    n_requests: int = 60
    dry_run_n_requests: int = 20
    rolling_window: int = 10
    seed: int = 4000


@dataclass(frozen=True)
class PricingConfig:
    default_input_per_1m_usd: float = 0.40
    default_output_per_1m_usd: float = 0.40
    tier1_per_1k_calls_usd: float = 0.05
    models: Dict[str, Dict[str, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class FiguresConfig:
    show_titles: bool = True
    dpi: int = 300
    formats: List[str] = field(default_factory=lambda: ["png"])


@dataclass(frozen=True)
class WsdreamProtocolConfig:
    n_pools: int = 30
    pool_size: int = 20
    min_observations: int = 30
    seed: int = 9000
    n_trials: int = 10
    n_rounds: int = 20
    max_drift_users: int = 100
    dry_run_n_trials: int = 2
    dry_run_n_rounds: int = 6

    @property
    def base_seed(self) -> int:
        return self.seed


@dataclass(frozen=True)
class CloudIaasConfig:
    n_pools: int = 30
    pool_size: int = 200
    seed: int = 7000
    baselines_temperature: float = 0.1
    cloud_iaas_memory_path: str = "memory_store/agent_memory_cloud_iaas.jsonl"
    cloud_iaas_archetypes: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentConfig:
    k_memory: int = 3
    tool_menu: List[str] = field(
        default_factory=lambda: ["weighted_sum", "topsis", "skyline_then_topsis"]
    )


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    stability: StabilityConfig = field(default_factory=StabilityConfig)
    scalability: ScalabilityConfig = field(default_factory=ScalabilityConfig)
    missingness: MissingnessConfig = field(default_factory=MissingnessConfig)
    online_stream: OnlineStreamConfig = field(default_factory=OnlineStreamConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    figures: FiguresConfig = field(default_factory=FiguresConfig)
    wsdream: WsdreamProtocolConfig = field(default_factory=WsdreamProtocolConfig)
    cloud_iaas: CloudIaasConfig = field(default_factory=CloudIaasConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)


def _filter_fields(cls: type, data: Dict[str, Any]) -> Dict[str, Any]:
    valid = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in data.items() if k in valid}


def _normalize_alias_keys(data: Dict[str, Any], aliases: Dict[str, str]) -> Dict[str, Any]:
    out = dict(data)
    for src, dst in aliases.items():
        if src in out and dst not in out:
            out[dst] = out.pop(src)
    return out


def load_config(path: Path | str = "config.yaml") -> AppConfig:
    load_dotenv()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found at {p}")
    raw: Dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    proto_raw = raw.get("protocol", {})
    eval_raw = _normalize_alias_keys(raw.get("eval", proto_raw.get("stable", {})), {"base_seed": "seed"})
    drift_raw = _normalize_alias_keys(
        raw.get("drift", proto_raw.get("drift", {})),
        {"base_seed": "seed", "n_rounds": "drift_rounds"},
    )
    wsdream_raw = _normalize_alias_keys(raw.get("wsdream", proto_raw.get("wsdream", {})), {"base_seed": "seed"})

    eval_cfg = EvalConfig(**_filter_fields(EvalConfig, eval_raw))
    drift_cfg = DriftConfig(**_filter_fields(DriftConfig, drift_raw))
    wsdream_cfg = WsdreamProtocolConfig(**_filter_fields(WsdreamProtocolConfig, wsdream_raw))

    paths_cfg = PathsConfig(**_filter_fields(PathsConfig, raw.get("paths", {})))
    cloud_iaas_raw = dict(raw.get("cloud_iaas", {}))
    cloud_iaas_raw.setdefault("cloud_iaas_memory_path", paths_cfg.cloud_iaas_memory_path)

    return AppConfig(
        llm=LLMConfig(**_filter_fields(LLMConfig, raw.get("llm", {}))),
        cascade=CascadeConfig(**_filter_fields(CascadeConfig, raw.get("cascade", {}))),
        rate_limit=RateLimitConfig(**_filter_fields(RateLimitConfig, raw.get("rate_limit", {}))),
        paths=paths_cfg,
        calibration=CalibrationConfig(**_filter_fields(CalibrationConfig, raw.get("calibration", {}))),
        eval=eval_cfg,
        drift=drift_cfg,
        stability=StabilityConfig(**_filter_fields(StabilityConfig, raw.get("stability", {}))),
        scalability=ScalabilityConfig(**_filter_fields(ScalabilityConfig, raw.get("scalability", {}))),
        missingness=MissingnessConfig(**_filter_fields(MissingnessConfig, raw.get("missingness", {}))),
        online_stream=OnlineStreamConfig(**_filter_fields(OnlineStreamConfig, raw.get("online_stream", {}))),
        pricing=PricingConfig(**_filter_fields(PricingConfig, raw.get("pricing", {}))),
        figures=FiguresConfig(**_filter_fields(FiguresConfig, raw.get("figures", {}))),
        wsdream=wsdream_cfg,
        cloud_iaas=CloudIaasConfig(**_filter_fields(CloudIaasConfig, cloud_iaas_raw)),
        agent=AgentConfig(**_filter_fields(AgentConfig, raw.get("agent", {}))),
    )
