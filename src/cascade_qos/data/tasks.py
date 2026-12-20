"""Task profiles, held-out tasks, and lookup/fixed baseline weights."""
from __future__ import annotations

from dataclasses import dataclass
import difflib
import re
from typing import Dict, List, Optional, Sequence

from cascade_qos.types import (
    CLOUD_IAAS_ATTRIBUTE_COLUMNS,
    QWS_ATTRIBUTE_COLUMNS,
    HeldOutTask,
    TaskProfile,
)

Weights = Dict[str, float]

TASK_PROFILES: List[TaskProfile] = [
    TaskProfile(
        key="streaming",
        name="Streaming",
        description=(
            "We need a service to power real-time video and audio delivery to "
            "end users. Sustained throughput and low end-to-end latency matter "
            "far more than anything else -- a brief buffering stall is "
            "immediately visible to viewers, but a rare failed request that "
            "gets silently retried is not a big deal."
        ),
        dominant_attributes=["throughput", "response_time", "latency"],
    ),
    TaskProfile(
        key="financial_transaction",
        name="Financial transaction",
        description=(
            "This service will sit behind a banking/payments backend that "
            "processes real money transfers. It must be up when customers need "
            "it and it must not silently drop or corrupt a transaction -- "
            "availability and reliability are non-negotiable, even if that "
            "means somewhat higher response times."
        ),
        dominant_attributes=["reliability", "availability"],
    ),
    TaskProfile(
        key="batch_processing",
        name="Batch processing",
        description=(
            "We're running large, unattended overnight data-processing jobs. "
            "Nobody is watching the job run, so it needs to actually finish "
            "without failing partway through, and it needs to chew through a "
            "large volume of records efficiently. Response time for any single "
            "call barely matters since nothing is waiting on it interactively."
        ),
        dominant_attributes=["throughput", "successability"],
    ),
    TaskProfile(
        key="low_cost_prototype",
        name="Low-cost prototype",
        description=(
            "This is an early-stage hobby project with no dedicated ops team "
            "and no budget for support contracts. Whatever we pick needs to be "
            "well documented and easy to integrate correctly on the first try, "
            "since we can't afford to spend days debugging an unfamiliar API "
            "with poor docs."
        ),
        dominant_attributes=["documentation", "best_practices"],
    ),
    TaskProfile(
        key="iot_telemetry_ingestion",
        name="IoT telemetry ingestion",
        description=(
            "We have thousands of small sensor devices each sending tiny "
            "telemetry messages many times per minute. Each individual call "
            "needs to complete quickly and needs to actually succeed, since a "
            "failed telemetry push usually just means that data point is lost "
            "forever rather than retried."
        ),
        dominant_attributes=["response_time", "successability"],
    ),
    TaskProfile(
        key="compliance_sensitive_backend",
        name="Compliance-sensitive backend",
        description=(
            "This service will be used in a regulated industry where we will "
            "be audited on standards conformance. It needs to demonstrably "
            "follow established web service best practices and compliance "
            "requirements -- an auditor rejecting our vendor choice is a "
            "bigger problem for us than a slightly slower response time."
        ),
        dominant_attributes=["compliance", "best_practices"],
    ),
]

TASK_PROFILE_BY_KEY = {p.key: p for p in TASK_PROFILES}

HELD_OUT_TASKS: List[HeldOutTask] = [
    HeldOutTask(
        description=(
            "Picking a backend for a live sports-score push notification "
            "feed -- fans should see a goal within a second or two of it "
            "happening, or the notification is basically worthless."
        ),
        nearest_profile_key="streaming",
        note="Paraphrase of the streaming/low-latency concern in a different domain.",
    ),
    HeldOutTask(
        description=(
            "This will handle payroll disbursement for a mid-size company. "
            "If a payment silently fails or the service is down on payday, "
            "that's a serious problem for a lot of people at once."
        ),
        nearest_profile_key="financial_transaction",
        note="Domain-shifted paraphrase of the financial-transaction profile.",
    ),
    HeldOutTask(
        description=(
            "We need to re-index our entire product catalog against a "
            "third-party enrichment API once a week, several million SKUs "
            "in one run, kicked off by a cron job with nobody watching it."
        ),
        nearest_profile_key="batch_processing",
        note="Paraphrase of batch processing with different domain vocabulary.",
    ),
    HeldOutTask(
        description=(
            "A student side-project with zero budget -- whatever we choose "
            "has to have clear examples we can copy-paste from, because "
            "none of us has time to read a spec to figure out the request "
            "format."
        ),
        nearest_profile_key="low_cost_prototype",
        note="Paraphrase of the low-cost/hobby profile.",
    ),
    HeldOutTask(
        description=(
            "Selecting a service for a smart-thermostat fleet reporting "
            "temperature readings every few seconds; missing one reading "
            "occasionally is fine, but the request needs to return before "
            "the next reading is already due."
        ),
        nearest_profile_key="iot_telemetry_ingestion",
        note="Paraphrase of IoT ingestion using a different device type.",
    ),
    HeldOutTask(
        description=(
            "We're being audited under an industry standards framework "
            "next quarter and need every vendor in the stack to have a "
            "clean conformance story on paper, or we risk failing the audit."
        ),
        nearest_profile_key="compliance_sensitive_backend",
        note="Paraphrase of compliance-sensitive profile with audit framing.",
    ),
    HeldOutTask(
        description=(
            "We need one service that has to be both extremely reliable "
            "AND extremely fast, because it's a real-time fraud check that "
            "runs synchronously before a financial transaction is approved."
        ),
        nearest_profile_key="financial_transaction",
        note="Blend of two profiles' concerns (reliability + speed).",
    ),
    HeldOutTask(
        description=(
            "Just need something that works for a weekend hackathon demo "
            "in front of a few judges; it only has to survive a 10-minute "
            "demo, nothing about it needs to be production-grade."
        ),
        nearest_profile_key="low_cost_prototype",
        note="Novel scenario with no close analogue among the six profiles.",
    ),
]

PARAPHRASED_TASKS: Dict[str, List[str]] = {
    "streaming": [
        "Real-time video and audio streaming backend where sustained throughput and minimal end-to-end latency are critical, while an occasional retried request is acceptable.",
        "Live media delivery service prioritizing high throughput and low latency over rare silent retries.",
    ],
    "financial_transaction": [
        "Banking and payments backend handling real money transfers where uptime, availability, and fault-free reliability are strictly required even at higher response times.",
        "Core payment settlement service requiring maximum availability and transaction reliability without silent drops.",
    ],
    "batch_processing": [
        "Unattended overnight bulk data-processing pipeline needing high throughput and reliable job completion without mid-run failures; single-call response time is unimportant.",
        "Large-scale scheduled batch analytics job prioritizing high record throughput and execution successability over per-call speed.",
    ],
    "low_cost_prototype": [
        "Early-stage hobby prototype with zero ops team and no support budget, needing clear documentation and adherence to engineering best practices for quick integration.",
        "Small prototype project without dedicated ops requiring thorough service documentation and clean best-practices APIs.",
    ],
    "iot_telemetry_ingestion": [
        "High-frequency IoT sensor fleet sending tiny telemetry payloads every minute where fast response time and high successability prevent data loss.",
        "Thousands of connected sensors pushing frequent small telemetry updates needing quick response times and reliable request success.",
    ],
    "compliance_sensitive_backend": [
        "Regulated enterprise backend facing external standards audits that must strictly satisfy compliance and web-service best practices over raw speed.",
        "Audit-regulated industry service where standards compliance and engineering best practices outweigh minor response-time differences.",
    ],
}


def all_task_keys() -> List[str]:
    return [p.key for p in TASK_PROFILES]


GLOBAL_FIXED_WEIGHTS: Weights = {c: 1.0 / len(QWS_ATTRIBUTE_COLUMNS) for c in QWS_ATTRIBUTE_COLUMNS}

TASK_LOOKUP_TABLE: Dict[str, Weights] = {
    "streaming": {
        "response_time": 0.20,
        "availability": 0.05,
        "throughput": 0.32,
        "successability": 0.05,
        "reliability": 0.05,
        "compliance": 0.03,
        "best_practices": 0.03,
        "latency": 0.22,
        "documentation": 0.05,
    },
    "financial_transaction": {
        "response_time": 0.08,
        "availability": 0.27,
        "throughput": 0.05,
        "successability": 0.08,
        "reliability": 0.30,
        "compliance": 0.10,
        "best_practices": 0.05,
        "latency": 0.02,
        "documentation": 0.05,
    },
    "batch_processing": {
        "response_time": 0.05,
        "availability": 0.08,
        "throughput": 0.34,
        "successability": 0.26,
        "reliability": 0.10,
        "compliance": 0.03,
        "best_practices": 0.03,
        "latency": 0.06,
        "documentation": 0.05,
    },
    "low_cost_prototype": {
        "response_time": 0.06,
        "availability": 0.08,
        "throughput": 0.06,
        "successability": 0.06,
        "reliability": 0.08,
        "compliance": 0.10,
        "best_practices": 0.28,
        "latency": 0.04,
        "documentation": 0.24,
    },
    "iot_telemetry_ingestion": {
        "response_time": 0.30,
        "availability": 0.08,
        "throughput": 0.05,
        "successability": 0.28,
        "reliability": 0.10,
        "compliance": 0.03,
        "best_practices": 0.03,
        "latency": 0.08,
        "documentation": 0.05,
    },
    "compliance_sensitive_backend": {
        "response_time": 0.05,
        "availability": 0.10,
        "throughput": 0.03,
        "successability": 0.05,
        "reliability": 0.12,
        "compliance": 0.32,
        "best_practices": 0.24,
        "latency": 0.02,
        "documentation": 0.07,
    },
}


def _validate_table(table: Dict[str, Weights], global_w: Weights, attrs: Sequence[str]) -> None:
    for key, w in table.items():
        if set(w.keys()) != set(attrs):
            raise ValueError(f"profile '{key}': attribute mismatch")
        if abs(sum(w.values()) - 1.0) > 1e-6:
            raise ValueError(f"profile '{key}': weights must sum to 1.0")
    if abs(sum(global_w.values()) - 1.0) > 1e-6:
        raise ValueError("global weights must sum to 1.0")


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "need", "needs", "no", "not", "of", "on", "or",
    "our", "that", "the", "this", "to", "we", "where", "will", "with",
}


def _tokenize_intent(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1}


def _lookup_from_table(
    profile_key: str,
    table: Dict[str, Weights],
    global_w: Weights,
    fallback: str = "nearest",
    similarity_cutoff: float = 0.5,
    profiles: Optional[Sequence[TaskProfile]] = None,
) -> Weights:
    key = profile_key.strip().lower().replace(" ", "_").replace("-", "_")
    if key in table:
        return dict(table[key])
    if fallback == "raise":
        raise KeyError(f"no lookup-table entry for profile_key={profile_key!r}")
    if fallback == "global":
        return dict(global_w)
    if fallback != "nearest":
        raise ValueError(f"unknown fallback mode: {fallback}")
    if profiles:
        q_tokens = _tokenize_intent(profile_key)
        if q_tokens:
            best_key: Optional[str] = None
            best_score = 0.0
            for prof in profiles:
                if prof.key not in table:
                    continue
                ref_tokens = (
                    _tokenize_intent(prof.key.replace("_", " "))
                    | _tokenize_intent(prof.name)
                    | _tokenize_intent(prof.description)
                    | _tokenize_intent(" ".join(a.replace("_", " ") for a in prof.dominant_attributes))
                )
                overlap = len(q_tokens & ref_tokens)
                if overlap == 0:
                    continue
                score = overlap / max(1.0, (len(q_tokens) * len(ref_tokens)) ** 0.5)
                if score > best_score:
                    best_score = score
                    best_key = prof.key
            if best_key is not None and best_score >= 0.05:
                return dict(table[best_key])
    matches = difflib.get_close_matches(key, list(table.keys()), n=1, cutoff=similarity_cutoff)
    return dict(table[matches[0]]) if matches else dict(global_w)


def get_lookup_weights(
    profile_key: str,
    fallback: str = "nearest",
    similarity_cutoff: float = 0.5,
) -> Weights:
    return _lookup_from_table(
        profile_key,
        TASK_LOOKUP_TABLE,
        GLOBAL_FIXED_WEIGHTS,
        fallback,
        similarity_cutoff,
        profiles=TASK_PROFILES,
    )


def nearest_profile_key(profile_key: str, similarity_cutoff: float = 0.5) -> Optional[str]:
    key = profile_key.strip().lower().replace(" ", "_").replace("-", "_")
    if key in TASK_LOOKUP_TABLE:
        return key
    matches = difflib.get_close_matches(key, list(TASK_LOOKUP_TABLE.keys()), n=1, cutoff=similarity_cutoff)
    return matches[0] if matches else None


WSDREAM_ATTRIBUTE_COLUMNS = ["response_time", "throughput"]
WSDREAM_GLOBAL_FIXED_WEIGHTS: Weights = {"response_time": 0.5, "throughput": 0.5}
WSDREAM_TASK_LOOKUP_TABLE: Dict[str, Weights] = {
    "streaming": {"response_time": 0.10, "throughput": 0.90},
    "iot_telemetry_ingestion": {"response_time": 0.90, "throughput": 0.10},
}

WSDREAM_TASK_PROFILES: List[TaskProfile] = [
    TaskProfile(
        key="streaming",
        name=TASK_PROFILE_BY_KEY["streaming"].name,
        description=TASK_PROFILE_BY_KEY["streaming"].description,
        dominant_attributes=["throughput", "response_time"],
    ),
    TaskProfile(
        key="iot_telemetry_ingestion",
        name=TASK_PROFILE_BY_KEY["iot_telemetry_ingestion"].name,
        description=TASK_PROFILE_BY_KEY["iot_telemetry_ingestion"].description,
        dominant_attributes=["response_time", "throughput"],
    ),
]
WSDREAM_TASK_PROFILE_BY_KEY = {p.key: p for p in WSDREAM_TASK_PROFILES}


def get_wsdream_lookup_weights(
    profile_key: str,
    fallback: str = "nearest",
    similarity_cutoff: float = 0.5,
) -> Weights:
    return _lookup_from_table(
        profile_key,
        WSDREAM_TASK_LOOKUP_TABLE,
        WSDREAM_GLOBAL_FIXED_WEIGHTS,
        fallback,
        similarity_cutoff,
        profiles=WSDREAM_TASK_PROFILES,
    )


@dataclass(frozen=True)
class CloudIaaSTask:
    task_key: str
    tier: str
    archetype_key: Optional[str]
    description: str
    weights: Weights
    family_id: str = ""
    is_ood: bool = False
    paraphrases: tuple[str, ...] = ()


CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS: Weights = {
    c: 1.0 / len(CLOUD_IAAS_ATTRIBUTE_COLUMNS) for c in CLOUD_IAAS_ATTRIBUTE_COLUMNS
}

CLOUD_IAAS_TASK_PROFILES: List[TaskProfile] = [
    TaskProfile(
        key="compute_heavy",
        name="Compute heavy",
        description="CPU-bound compilation, scientific simulation, or API workers needing high vCPU count and predictable on-demand pricing.",
        dominant_attributes=["vcpu", "on_demand_usd_hr"],
    ),
    TaskProfile(
        key="memory_optimized",
        name="Memory optimized",
        description="In-memory databases, Redis caches, or large graph analytics requiring high RAM capacity with steady uptime.",
        dominant_attributes=["memory_gb", "on_demand_usd_hr"],
    ),
    TaskProfile(
        key="gpu_accelerated",
        name="GPU accelerated",
        description="Deep learning training, LLM inference, or CUDA rendering workloads prioritizing GPU count and memory.",
        dominant_attributes=["gpu_count", "memory_gb", "vcpu"],
    ),
    TaskProfile(
        key="low_cost_batch",
        name="Low-cost batch",
        description="Fault-tolerant, preemptible batch jobs or CI runners optimizing for the lowest spot and on-demand hourly cost.",
        dominant_attributes=["spot_usd_hr", "on_demand_usd_hr", "vcpu"],
    ),
    TaskProfile(
        key="high_network_io",
        name="High network I/O",
        description="Distributed proxies, ingress gateways, or real-time stream routers demanding high network bandwidth.",
        dominant_attributes=["network_gbps", "vcpu"],
    ),
    TaskProfile(
        key="storage_intensive",
        name="Storage intensive",
        description="Search indexing, time-series ingestion, or local scratch analytics needing large fast local NVMe storage.",
        dominant_attributes=["storage_gb", "memory_gb"],
    ),
]
CLOUD_IAAS_TASK_PROFILE_BY_KEY = {p.key: p for p in CLOUD_IAAS_TASK_PROFILES}

CLOUD_IAAS_LOOKUP_TABLE: Dict[str, Weights] = {
    "compute_heavy": {
        "vcpu": 0.45, "memory_gb": 0.15, "gpu_count": 0.02, "network_gbps": 0.08,
        "storage_gb": 0.05, "on_demand_usd_hr": 0.20, "spot_usd_hr": 0.05,
    },
    "memory_optimized": {
        "vcpu": 0.15, "memory_gb": 0.48, "gpu_count": 0.02, "network_gbps": 0.07,
        "storage_gb": 0.06, "on_demand_usd_hr": 0.17, "spot_usd_hr": 0.05,
    },
    "gpu_accelerated": {
        "vcpu": 0.12, "memory_gb": 0.18, "gpu_count": 0.48, "network_gbps": 0.08,
        "storage_gb": 0.04, "on_demand_usd_hr": 0.05, "spot_usd_hr": 0.05,
    },
    "low_cost_batch": {
        "vcpu": 0.16, "memory_gb": 0.08, "gpu_count": 0.02, "network_gbps": 0.04,
        "storage_gb": 0.05, "on_demand_usd_hr": 0.25, "spot_usd_hr": 0.40,
    },
    "high_network_io": {
        "vcpu": 0.20, "memory_gb": 0.12, "gpu_count": 0.02, "network_gbps": 0.46,
        "storage_gb": 0.05, "on_demand_usd_hr": 0.10, "spot_usd_hr": 0.05,
    },
    "storage_intensive": {
        "vcpu": 0.12, "memory_gb": 0.18, "gpu_count": 0.02, "network_gbps": 0.10,
        "storage_gb": 0.43, "on_demand_usd_hr": 0.10, "spot_usd_hr": 0.05,
    },
}

CLOUD_IAAS_TASKS: List[CloudIaaSTask] = [
    CloudIaaSTask(
        "iaas_easy_01", "easy", "compute_heavy",
        "Stateless microservice fleet and C++ build workers needing maximum vCPU cores at reasonable on-demand cost.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["compute_heavy"]),
    ),
    CloudIaaSTask(
        "iaas_easy_02", "easy", "memory_optimized",
        "Production Redis and in-memory SQL caching cluster requiring large RAM capacity and steady on-demand availability.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["memory_optimized"]),
    ),
    CloudIaaSTask(
        "iaas_easy_03", "easy", "gpu_accelerated",
        "PyTorch multi-GPU training and transformer inference nodes prioritizing high GPU count and host memory.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["gpu_accelerated"]),
    ),
    CloudIaaSTask(
        "iaas_easy_04", "easy", "low_cost_batch",
        "Interrupt-tolerant nightly ETL and CI test runners optimizing aggressively for the lowest spot and on-demand hourly price.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["low_cost_batch"]),
    ),
    CloudIaaSTask(
        "iaas_easy_05", "easy", "high_network_io",
        "High-throughput reverse proxy and distributed Kafka broker needing maximum network Gbps bandwidth.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["high_network_io"]),
    ),
    CloudIaaSTask(
        "iaas_easy_06", "easy", "storage_intensive",
        "Elasticsearch hot-tier nodes and local ClickHouse analytics needing large local NVMe storage capacity.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["storage_intensive"]),
    ),
    CloudIaaSTask(
        "iaas_easy_07", "easy", "compute_heavy",
        "CPU-intensive Monte Carlo financial risk simulation prioritizing raw vCPU count and stable on-demand pricing.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["compute_heavy"]),
    ),
    CloudIaaSTask(
        "iaas_easy_08", "easy", "low_cost_batch",
        "Preemptible video transcoding worker pool minimizing spot hourly spend with modest vCPU capacity.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["low_cost_batch"]),
    ),
    CloudIaaSTask(
        "iaas_medium_01", "medium", "compute_heavy",
        "Parallel Rust and LLVM compiler farm where wall-clock time scales linearly with virtual processor threads and we cannot risk spot eviction.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["compute_heavy"]),
    ),
    CloudIaaSTask(
        "iaas_medium_02", "medium", "memory_optimized",
        "Keeping a 200 GB knowledge graph resident without swapping to disk so graph traversals stay sub-millisecond.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["memory_optimized"]),
    ),
    CloudIaaSTask(
        "iaas_medium_03", "medium", "gpu_accelerated",
        "Serving quantized 70B vision-language models for interactive image generation requiring dedicated accelerator cards.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["gpu_accelerated"]),
    ),
    CloudIaaSTask(
        "iaas_medium_04", "medium", "low_cost_batch",
        "Checkpointed genomic alignment sweeps that pause cleanly on preemption and care almost exclusively about pennies per hour.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["low_cost_batch"]),
    ),
    CloudIaaSTask(
        "iaas_medium_05", "medium", "high_network_io",
        "Edge CDN origin shield saturating NIC links while fanning out live telemetry streams to downstream consumers.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["high_network_io"]),
    ),
    CloudIaaSTask(
        "iaas_medium_06", "medium", "storage_intensive",
        "Terabyte-scale local scratch space for DuckDB Parquet compaction and temporary shuffle files.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["storage_intensive"]),
    ),
    CloudIaaSTask(
        "iaas_medium_07", "medium", "memory_optimized",
        "SAP-style enterprise ERP state server that crashes if working set exceeds physical RAM.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["memory_optimized"]),
    ),
    CloudIaaSTask(
        "iaas_medium_08", "medium", "high_network_io",
        "Cross-region WireGuard mesh concentrator limited strictly by packet-per-second and link bandwidth.",
        dict(CLOUD_IAAS_LOOKUP_TABLE["high_network_io"]),
    ),
    CloudIaaSTask(
        "iaas_hard_01", "hard", None,
        "Strict startup budget: run medium-sized LLM batch inference on spot GPUs, balancing GPU count, sufficient host RAM, and ultra-low spot price.",
        {
            "vcpu": 0.06, "memory_gb": 0.22, "gpu_count": 0.34, "network_gbps": 0.04,
            "storage_gb": 0.04, "on_demand_usd_hr": 0.05, "spot_usd_hr": 0.25,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_02", "hard", None,
        "Real-time distributed feature store serving ML embeddings over 25+ Gbps links while holding hot tensors in RAM and keeping on-demand cost controlled.",
        {
            "vcpu": 0.10, "memory_gb": 0.30, "gpu_count": 0.02, "network_gbps": 0.30,
            "storage_gb": 0.08, "on_demand_usd_hr": 0.18, "spot_usd_hr": 0.02,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_03", "hard", None,
        "Preemptible petabyte-scale Spark shuffle workers needing high local NVMe disk, fast network for shuffles, and cheap spot rates.",
        {
            "vcpu": 0.10, "memory_gb": 0.10, "gpu_count": 0.02, "network_gbps": 0.24,
            "storage_gb": 0.26, "on_demand_usd_hr": 0.04, "spot_usd_hr": 0.24,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_04", "hard", None,
        "Synchronous multi-tenant SaaS API tier requiring strong vCPU throughput, generous RAM, and predictable non-preemptible pricing.",
        {
            "vcpu": 0.30, "memory_gb": 0.28, "gpu_count": 0.02, "network_gbps": 0.10,
            "storage_gb": 0.04, "on_demand_usd_hr": 0.24, "spot_usd_hr": 0.02,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_05", "hard", None,
        "Autonomous-driving sensor replay pipeline streaming raw LiDAR from local NVMe into multiple GPUs over high-bandwidth interconnects.",
        {
            "vcpu": 0.08, "memory_gb": 0.12, "gpu_count": 0.30, "network_gbps": 0.22,
            "storage_gb": 0.22, "on_demand_usd_hr": 0.04, "spot_usd_hr": 0.02,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_06", "hard", None,
        "Budget-capped bioinformatics assembly: needs huge RAM for de Bruijn graphs and decent vCPU, but must run on spot instances to stay under grant budget.",
        {
            "vcpu": 0.18, "memory_gb": 0.36, "gpu_count": 0.02, "network_gbps": 0.04,
            "storage_gb": 0.10, "on_demand_usd_hr": 0.04, "spot_usd_hr": 0.26,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_07", "hard", None,
        "Low-latency HFT market-data feed handler needing fast network NICs, high single-node vCPU, local NVMe tick logging, and zero spot eviction risk.",
        {
            "vcpu": 0.26, "memory_gb": 0.12, "gpu_count": 0.02, "network_gbps": 0.32,
            "storage_gb": 0.16, "on_demand_usd_hr": 0.10, "spot_usd_hr": 0.02,
        },
    ),
    CloudIaaSTask(
        "iaas_hard_08", "hard", None,
        "Balanced general-purpose staging environment weighting compute, memory, network, and both on-demand and spot pricing fairly evenly.",
        {
            "vcpu": 0.20, "memory_gb": 0.20, "gpu_count": 0.05, "network_gbps": 0.15,
            "storage_gb": 0.10, "on_demand_usd_hr": 0.15, "spot_usd_hr": 0.15,
        },
    ),
]


def get_cloud_iaas_lookup_weights(
    profile_key: str,
    fallback: str = "nearest",
    similarity_cutoff: float = 0.5,
) -> Weights:
    return _lookup_from_table(
        profile_key,
        CLOUD_IAAS_LOOKUP_TABLE,
        CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS,
        fallback,
        similarity_cutoff,
        profiles=CLOUD_IAAS_TASK_PROFILES,
    )


def _build_cloud_iaas_splits() -> Dict[str, List[CloudIaaSTask]]:
    from cascade_qos.data.cloud_iaas_splits import _CAL_SPECS, _TEST_SPECS, _TRAIN_SPECS

    splits: Dict[str, List[CloudIaaSTask]] = {}
    for split_name, specs in (("train", _TRAIN_SPECS), ("cal", _CAL_SPECS), ("test", _TEST_SPECS)):
        splits[split_name] = [
            CloudIaaSTask(
                task_key=task_key,
                tier=tier,
                archetype_key=archetype_key,
                description=description,
                weights=dict(weights),
                family_id=family_id,
                is_ood=is_ood,
                paraphrases=paraphrases,
            )
            for task_key, family_id, tier, archetype_key, is_ood, description, paraphrases, weights in specs
        ]
    return splits


CLOUD_IAAS_SPLITS: Dict[str, List[CloudIaaSTask]] = _build_cloud_iaas_splits()


_validate_table(TASK_LOOKUP_TABLE, GLOBAL_FIXED_WEIGHTS, QWS_ATTRIBUTE_COLUMNS)
_validate_table(WSDREAM_TASK_LOOKUP_TABLE, WSDREAM_GLOBAL_FIXED_WEIGHTS, WSDREAM_ATTRIBUTE_COLUMNS)
_validate_table(CLOUD_IAAS_LOOKUP_TABLE, CLOUD_IAAS_GLOBAL_FIXED_WEIGHTS, CLOUD_IAAS_ATTRIBUTE_COLUMNS)
for _t in CLOUD_IAAS_TASKS:
    if set(_t.weights.keys()) != set(CLOUD_IAAS_ATTRIBUTE_COLUMNS):
        raise ValueError(f"{_t.task_key}: attribute mismatch")
    if abs(sum(_t.weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"{_t.task_key}: weights must sum to 1.0")
