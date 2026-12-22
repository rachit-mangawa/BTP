"""Typed configuration loader for cascade_qos."""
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


@dataclass(frozen=True)
class CascadeConfig:
    tier1_backend: str = "gemini_decision"
    embedder_model: str = "all-MiniLM-L6-v2"
    similarity_threshold: float = 0.85
    confidence_threshold: float = 0.70
    write_back_confidence_threshold: float = 0.80
    confidence_agg: str = "mean"
    write_back_tier1: bool = True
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
    runs_dir: str = "results/runs"
    tables_dir: str = "results/tables"
    figures_dir: str = "results/figures"


@dataclass(frozen=True)
class EvalConfig:
    n_pools: int = 30
    pool_size: int = 20
    n_passes: int = 2
    seed: int = 1000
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
    pool_size: int = 20
    drift_rounds: int = 20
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
class SweepConfig:
    n_pools: int = 3
    pool_size: int = 25
    seed: int = 1000
    thresholds: List[float] = field(
        default_factory=lambda: [0.0] + [round(0.35 + 0.025 * i, 3) for i in range(13)] + [1.0]
    )
    random_router_trials: int = 200
    random_router_seed: int = 42
    n_profiles: int = 6
    n_held_out: int = 4


@dataclass(frozen=True)
class StabilityConfig:
    stability_repeats: int = 5
    n_tasks: int = 6
    pool_size: int = 25
    seed: int = 1000
    stability_temperatures: List[float] = field(default_factory=lambda: [0.0, 0.7])


@dataclass(frozen=True)
class ScalabilityConfig:
    pool_sizes: List[int] = field(default_factory=lambda: [25, 100, 500, 2507])
    n_repeats: int = 3
    seed: int = 2000


@dataclass(frozen=True)
class MissingnessConfig:
    fractions: List[float] = field(default_factory=lambda: [0.0, 0.10, 0.25])
    imputation_strategy: str = "column_mean"
    n_pools: int = 5
    pool_size: int = 20
    seed: int = 3000


@dataclass(frozen=True)
class OnlineStreamConfig:
    n_requests: int = 60
    rolling_window: int = 10
    seed: int = 4000


@dataclass(frozen=True)
class ThresholdGridConfig:
    similarity_thresholds: List[float] = field(default_factory=lambda: [0.75, 0.80, 0.85, 0.90, 0.95])
    confidence_thresholds: List[float] = field(default_factory=lambda: [0.50, 0.60, 0.70, 0.80, 0.90])
    n_pools: int = 3
    pool_size: int = 20
    seed: int = 6000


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

    @property
    def base_seed(self) -> int:
        return self.seed


@dataclass(frozen=True)
class CloudIaasConfig:
    n_pools: int = 20
    pool_size: int = 200
    seed: int = 7000
    cloud_iaas_memory_path: str = "memory_store/agent_memory_cloud_iaas.jsonl"
    cloud_iaas_archetypes: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ProtocolConfig:
    stable: EvalConfig = field(default_factory=EvalConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    wsdream: WsdreamProtocolConfig = field(default_factory=WsdreamProtocolConfig)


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
    eval: EvalConfig = field(default_factory=EvalConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    stability: StabilityConfig = field(default_factory=StabilityConfig)
    scalability: ScalabilityConfig = field(default_factory=ScalabilityConfig)
    missingness: MissingnessConfig = field(default_factory=MissingnessConfig)
    online_stream: OnlineStreamConfig = field(default_factory=OnlineStreamConfig)
    threshold_grid: ThresholdGridConfig = field(default_factory=ThresholdGridConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    figures: FiguresConfig = field(default_factory=FiguresConfig)
    wsdream: WsdreamProtocolConfig = field(default_factory=WsdreamProtocolConfig)
    cloud_iaas: CloudIaasConfig = field(default_factory=CloudIaasConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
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

    return AppConfig(
        llm=LLMConfig(**_filter_fields(LLMConfig, raw.get("llm", {}))),
        cascade=CascadeConfig(**_filter_fields(CascadeConfig, raw.get("cascade", {}))),
        rate_limit=RateLimitConfig(**_filter_fields(RateLimitConfig, raw.get("rate_limit", {}))),
        paths=PathsConfig(**_filter_fields(PathsConfig, raw.get("paths", {}))),
        eval=eval_cfg,
        drift=drift_cfg,
        sweep=SweepConfig(**_filter_fields(SweepConfig, raw.get("sweep", {}))),
        stability=StabilityConfig(**_filter_fields(StabilityConfig, raw.get("stability", {}))),
        scalability=ScalabilityConfig(**_filter_fields(ScalabilityConfig, raw.get("scalability", {}))),
        missingness=MissingnessConfig(**_filter_fields(MissingnessConfig, raw.get("missingness", {}))),
        online_stream=OnlineStreamConfig(**_filter_fields(OnlineStreamConfig, raw.get("online_stream", {}))),
        threshold_grid=ThresholdGridConfig(**_filter_fields(ThresholdGridConfig, raw.get("threshold_grid", {}))),
        pricing=PricingConfig(**_filter_fields(PricingConfig, raw.get("pricing", {}))),
        figures=FiguresConfig(**_filter_fields(FiguresConfig, raw.get("figures", {}))),
        wsdream=wsdream_cfg,
        cloud_iaas=CloudIaasConfig(**_filter_fields(CloudIaasConfig, raw.get("cloud_iaas", {}))),
        protocol=ProtocolConfig(stable=eval_cfg, drift=drift_cfg, wsdream=wsdream_cfg),
        agent=AgentConfig(**_filter_fields(AgentConfig, raw.get("agent", {}))),
    )
