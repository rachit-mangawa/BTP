"""Family-disjoint 3-way Cloud IaaS benchmark splits and OOD Hard tasks.

All ground-truth simplex weights are analytically derived from workload specs
over ``CLOUD_IAAS_ATTRIBUTE_COLUMNS`` and validated at import time.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from cascade_qos.types import CLOUD_IAAS_ATTRIBUTE_COLUMNS

Weights = Dict[str, float]


def _w(
    vcpu: float,
    memory_gb: float,
    gpu_count: float,
    network_gbps: float,
    storage_gb: float,
    on_demand_usd_hr: float,
    spot_usd_hr: float,
) -> Weights:
    weights = {
        "vcpu": vcpu,
        "memory_gb": memory_gb,
        "gpu_count": gpu_count,
        "network_gbps": network_gbps,
        "storage_gb": storage_gb,
        "on_demand_usd_hr": on_demand_usd_hr,
        "spot_usd_hr": spot_usd_hr,
    }
    total = sum(weights.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Cloud IaaS weights must sum to 1.0, got {total:.8f}: {weights}")
    return weights


# Tuple schema:
# (task_key, family_id, tier, archetype_key, is_ood, description, paraphrases, weights)
RawSplitSpec = Tuple[
    str,
    str,
    str,
    Optional[str],
    bool,
    str,
    Tuple[str, ...],
    Weights,
]

_TRAIN_SPECS: List[RawSplitSpec] = [
    (
        "iaas_train_01", "fam_train_01", "easy", "compute_heavy", False,
        "Stateless microservice fleet and C++ build workers needing maximum vCPU cores at predictable on-demand cost.",
        (
            "High-concurrency C++ compilation farm and stateless API tier prioritizing vCPU threads and steady on-demand rates.",
            "CPU-bound microservice backend requiring many virtual cores with reliable on-demand pricing.",
        ),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_train_02", "fam_train_02", "easy", "memory_optimized", False,
        "Production Redis and in-memory SQL caching cluster requiring large RAM capacity and steady on-demand availability.",
        (
            "Low-latency Redis cache tier holding hot session state in physical memory with predictable on-demand billing.",
            "In-memory key-value store needing generous RAM capacity and stable non-preemptible pricing.",
        ),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_train_03", "fam_train_03", "easy", "gpu_accelerated", False,
        "PyTorch multi-GPU training and transformer inference nodes prioritizing high GPU count and host memory.",
        (
            "Deep learning training cluster needing multiple accelerators per host and sufficient system RAM.",
            "CUDA-accelerated neural network training fleet focused on GPU count and host memory.",
        ),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_train_04", "fam_train_04", "easy", "low_cost_batch", False,
        "Interrupt-tolerant nightly ETL and CI test runners optimizing aggressively for the lowest spot and on-demand hourly price.",
        (
            "Preemptible nightly data-prep jobs designed to minimize spot and on-demand hourly compute spend.",
            "Fault-tolerant CI runner pool seeking rock-bottom spot pricing with modest vCPU.",
        ),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_train_05", "fam_train_05", "easy", "high_network_io", False,
        "High-throughput reverse proxy and distributed Kafka broker needing maximum network Gbps bandwidth.",
        (
            "Ingress load-balancer and event-streaming broker bottlenecked on NIC throughput in Gbps.",
            "Edge routing tier prioritizing high network bandwidth and solid vCPU packet handling.",
        ),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_train_06", "fam_train_06", "easy", "storage_intensive", False,
        "Elasticsearch hot-tier nodes and local ClickHouse analytics needing large local NVMe storage capacity.",
        (
            "Log-indexing cluster requiring deep local NVMe disk space and healthy RAM for page cache.",
            "Columnar local-disk analytics nodes prioritizing storage_gb capacity over GPU or spot.",
        ),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_train_07", "fam_train_07", "easy", "compute_heavy", False,
        "CPU-intensive Monte Carlo financial risk simulation prioritizing raw vCPU count and stable on-demand pricing.",
        (
            "Parallel quantitative risk engine scaling with vCPU cores on reliable on-demand instances.",
            "Actuarial simulation workers needing high processor count and predictable hourly cost.",
        ),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_train_08", "fam_train_08", "easy", "memory_optimized", False,
        "Enterprise ERP state server that crashes if working set exceeds physical RAM.",
        (
            "Stateful monolith holding large business tables in memory to avoid disk swapping.",
            "RAM-bound ERP application tier requiring high memory_gb and steady on-demand uptime.",
        ),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_train_09", "fam_train_09", "easy", "gpu_accelerated", False,
        "Serving quantized 70B vision-language models for interactive image generation requiring dedicated accelerator cards.",
        (
            "Interactive multimodal inference server needing multiple GPUs and ample host memory.",
            "Low-latency generative vision backend prioritizing GPU count and system RAM.",
        ),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_train_10", "fam_train_10", "easy", "low_cost_batch", False,
        "Checkpointed genomic alignment sweeps that pause cleanly on preemption and care almost exclusively about pennies per hour.",
        (
            "Bioinformatics batch alignment jobs tolerant of spot interruptions to minimize hourly cost.",
            "Resumable sequence-mapping pipeline optimizing for cheap spot and on-demand rates.",
        ),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_train_11", "fam_train_11", "easy", "high_network_io", False,
        "Cross-region WireGuard mesh concentrator limited strictly by packet-per-second and link bandwidth.",
        (
            "Encrypted VPN gateway fleet requiring high network_gbps capacity and strong vCPU throughput.",
            "Mesh tunnel router bottlenecked on network bandwidth rather than storage or GPUs.",
        ),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_train_12", "fam_train_12", "easy", "storage_intensive", False,
        "Terabyte-scale local scratch space for DuckDB Parquet compaction and temporary shuffle files.",
        (
            "Local-NVMe Parquet compaction workers needing high storage_gb and moderate memory.",
            "Scratch-heavy analytical ETL nodes prioritizing fast local disk capacity.",
        ),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_train_13", "fam_train_13", "medium", None, False,
        "Distributed Spark SQL engine balancing high vCPU parallelism with large in-memory shuffle buffers.",
        (
            "In-memory Spark query executors needing both strong vCPU count and generous RAM.",
            "Analytical SQL cluster splitting priority evenly between compute cores and memory capacity.",
        ),
        _w(0.30, 0.315, 0.02, 0.075, 0.055, 0.185, 0.05),
    ),
    (
        "iaas_train_14", "fam_train_14", "medium", None, False,
        "Real-time gRPC API gateway doing heavy protobuf serialization alongside high network fan-out.",
        (
            "High-RPS gRPC edge proxy requiring both high network bandwidth and plenty of vCPU cores.",
            "Network-intensive API router balancing link Gbps with CPU serialization capacity.",
        ),
        _w(0.325, 0.135, 0.02, 0.27, 0.05, 0.15, 0.05),
    ),
    (
        "iaas_train_15", "fam_train_15", "medium", None, False,
        "Warm-tier time-series database holding recent metrics in RAM while flushing older blocks to local NVMe.",
        (
            "Metrics ingestion node needing both large memory_gb for active series and big local storage_gb.",
            "Time-series DB cluster weighting RAM and local disk capacity equally.",
        ),
        _w(0.135, 0.33, 0.02, 0.085, 0.245, 0.135, 0.05),
    ),
    (
        "iaas_train_16", "fam_train_16", "medium", None, False,
        "Preemptible CPU rendering farm for 3D animation frames that needs solid vCPU count at low spot cost.",
        (
            "Checkpointed Blender render workers balancing vCPU speed with cheap spot pricing.",
            "Interruptible frame-rendering nodes optimizing for compute cores and spot affordability.",
        ),
        _w(0.305, 0.115, 0.02, 0.06, 0.05, 0.225, 0.225),
    ),
    (
        "iaas_train_17", "fam_train_17", "medium", None, False,
        "Distributed parameter server syncing gradient updates across GPU workers over high-speed NICs.",
        (
            "Multi-node ML training workers needing both GPU accelerators and fast network bandwidth.",
            "GPU compute cluster with heavy all-reduce network traffic.",
        ),
        _w(0.16, 0.15, 0.25, 0.27, 0.045, 0.075, 0.05),
    ),
    (
        "iaas_train_18", "fam_train_18", "medium", None, False,
        "Local dataset caching node feeding multi-GPU training jobs from fast NVMe storage.",
        (
            "GPU training host with large local NVMe cache to keep accelerators fed.",
            "ML workstation node balancing GPU count with high local storage capacity.",
        ),
        _w(0.12, 0.18, 0.25, 0.09, 0.235, 0.075, 0.05),
    ),
    (
        "iaas_train_19", "fam_train_19", "medium", None, False,
        "CDN origin shield serving hot media chunks from local NVMe over saturated network interfaces.",
        (
            "Media edge cache needing both high network_gbps egress and large local disk storage.",
            "Streaming cache server prioritizing link bandwidth and local NVMe capacity.",
        ),
        _w(0.16, 0.15, 0.02, 0.28, 0.24, 0.10, 0.05),
    ),
    (
        "iaas_train_20", "fam_train_20", "medium", None, False,
        "Preemptible distributed web crawler buffering fetched pages in local storage on spot instances.",
        (
            "Fault-tolerant web-archiving fleet combining cheap spot rates with large local disk.",
            "Spot-based crawl workers needing ample local storage and low hourly spend.",
        ),
        _w(0.14, 0.13, 0.02, 0.07, 0.24, 0.175, 0.225),
    ),
    (
        "iaas_train_21", "fam_train_21", "medium", None, False,
        "Low-cost in-memory cache for staging environments running on preemptible instances.",
        (
            "Dev/staging Redis cluster balancing large RAM with aggressive spot cost savings.",
            "Preemptible memory-rich cache nodes for non-critical analytics.",
        ),
        _w(0.155, 0.28, 0.02, 0.055, 0.055, 0.21, 0.225),
    ),
    (
        "iaas_train_22", "fam_train_22", "medium", None, False,
        "HPC fluid-dynamics solver needing high vCPU count, strong memory bandwidth, and steady on-demand nodes.",
        (
            "CFD simulation cluster weighting CPU cores and RAM with predictable on-demand pricing.",
            "Scientific compute nodes requiring both vCPU and memory_gb.",
        ),
        _w(0.36, 0.249, 0.02, 0.077, 0.053, 0.191, 0.05),
    ),
    (
        "iaas_train_23", "fam_train_23", "medium", None, False,
        "Real-time fraud-scoring microservice holding feature tables in RAM while serving over high-speed NICs.",
        (
            "Low-latency ML scoring service needing high memory_gb and fast network_gbps.",
            "In-memory inference API balancing RAM capacity with network bandwidth.",
        ),
        _w(0.175, 0.30, 0.02, 0.265, 0.055, 0.135, 0.05),
    ),
    (
        "iaas_train_24", "fam_train_24", "medium", None, False,
        "Nightly static-analysis and fuzzing farm running on spot instances with modest CPU and cost focus.",
        (
            "Spot-fleet security fuzzer balancing vCPU throughput against low spot and on-demand prices.",
            "Automated code-scanning batch workers prioritizing cost efficiency and CPU cores.",
        ),
        _w(0.247, 0.101, 0.02, 0.052, 0.05, 0.235, 0.295),
    ),
    (
        "iaas_train_25", "fam_train_25", "medium", None, False,
        "Distributed graph-neural-network trainer combining GPU compute with large host RAM for subgraph sampling.",
        (
            "GNN training nodes requiring both GPU accelerators and high host memory_gb.",
            "Graph ML cluster balancing GPU count with large system memory.",
        ),
        _w(0.135, 0.33, 0.25, 0.075, 0.05, 0.11, 0.05),
    ),
]

_CAL_SPECS: List[RawSplitSpec] = [
    (
        "iaas_cal_01", "fam_cal_01", "easy", "compute_heavy", False,
        "Parallel Go microservice build runners needing high vCPU count and stable on-demand billing.",
        ("CI compilation workers for Go binaries prioritizing vCPU cores and on-demand pricing.", "CPU-heavy build agents with predictable hourly cost."),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_cal_02", "fam_cal_02", "easy", "compute_heavy", False,
        "Audio DSP transcoding service scaling linearly with vCPU threads on reliable on-demand hosts.",
        ("CPU-bound podcast audio processing workers requiring maximum vCPU.", "Live audio encoding tier prioritizing processor cores and on-demand stability."),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_cal_03", "fam_cal_03", "easy", "compute_heavy", False,
        "Server-side PDF rendering farm for enterprise invoices requiring high vCPU throughput.",
        ("Headless document-generation workers bottlenecked on vCPU cores.", "High-throughput PDF rasterization nodes with steady on-demand rates."),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_cal_04", "fam_cal_04", "easy", "compute_heavy", False,
        "Synchronous cryptographic signing workers needing strong per-node vCPU capacity.",
        ("CPU-intensive TLS and JWT signing tier prioritizing virtual cores.", "Compute-heavy security token service with predictable on-demand pricing."),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_cal_05", "fam_cal_05", "easy", "memory_optimized", False,
        "Memcached session store for e-commerce checkout requiring large RAM and zero eviction.",
        ("In-memory shopping-cart cache needing high memory_gb and steady on-demand uptime.", "RAM-heavy session tier avoiding disk spill."),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_cal_06", "fam_cal_06", "easy", "memory_optimized", False,
        "Neo4j social-graph traversal engine keeping the full adjacency index resident in RAM.",
        ("Graph database nodes requiring large physical memory for sub-millisecond hops.", "Memory-bound graph query cluster with predictable on-demand pricing."),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_cal_07", "fam_cal_07", "easy", "memory_optimized", False,
        "Hazelcast distributed data grid holding real-time inventory state in memory.",
        ("In-memory operational data grid prioritizing memory_gb capacity.", "RAM-intensive inventory state cluster on on-demand instances."),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_cal_08", "fam_cal_08", "easy", "memory_optimized", False,
        "In-memory OLAP cube server (Apache Druid historical/broker) needing high RAM.",
        ("Analytical OLAP cache tier requiring generous memory_gb.", "Memory-optimized BI dashboard backend with steady on-demand billing."),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_cal_09", "fam_cal_09", "easy", "gpu_accelerated", False,
        "Stable Diffusion XL batch image-synthesis workers needing multiple GPUs per node.",
        ("CUDA image-generation cluster prioritizing GPU count and host memory.", "Diffusion model inference fleet focused on accelerator count."),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_cal_10", "fam_cal_10", "easy", "gpu_accelerated", False,
        "Molecular dynamics simulation (GROMACS/AMBER) accelerated on multi-GPU nodes.",
        ("GPU-accelerated protein-folding compute nodes prioritizing gpu_count.", "Scientific CUDA simulation fleet needing high GPU density and RAM."),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_cal_11", "fam_cal_11", "easy", "gpu_accelerated", False,
        "Whisper large-v3 speech-to-text transcription fleet running on dedicated GPUs.",
        ("ASR audio-transcription nodes requiring high GPU count and host RAM.", "Real-time speech recognition cluster prioritizing accelerators."),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_cal_12", "fam_cal_12", "easy", "gpu_accelerated", False,
        "3D ray-tracing render farm using OptiX on multi-GPU cloud workstations.",
        ("GPU-accelerated ray-tracing nodes prioritizing gpu_count.", "Visual-effects CUDA render cluster with solid host memory."),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_cal_13", "fam_cal_13", "easy", "low_cost_batch", False,
        "Nightly database backup verification jobs running on cheap spot instances.",
        ("Fault-tolerant backup-restore test workers optimizing for spot_usd_hr.", "Preemptible QA verification batch optimizing hourly cost."),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_cal_14", "fam_cal_14", "easy", "low_cost_batch", False,
        "Asynchronous email-digest rendering queue tolerant of spot preemption.",
        ("Background notification batch workers minimizing spot and on-demand spend.", "Interruptible bulk-email generator prioritizing low hourly price."),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_cal_15", "fam_cal_15", "easy", "low_cost_batch", False,
        "Satellite imagery tiling pipeline with checkpointed chunks on spot VMs.",
        ("Preemptible geospatial tiling jobs optimizing aggressively for spot cost.", "Checkpointed map-tile batch workers seeking cheapest hourly rates."),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_cal_16", "fam_cal_16", "easy", "low_cost_batch", False,
        "Automated UI screenshot regression suite running on ephemeral spot workers.",
        ("Ephemeral browser-test runners prioritizing rock-bottom spot pricing.", "CI visual-diff batch pool optimizing for low spot_usd_hr."),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_cal_17", "fam_cal_17", "easy", "high_network_io", False,
        "Envoy service-mesh ingress tier handling tens of Gbps of TLS traffic.",
        ("High-bandwidth Envoy proxy fleet prioritizing network_gbps.", "TLS-terminating ingress nodes bottlenecked on NIC throughput."),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_cal_18", "fam_cal_18", "easy", "high_network_io", False,
        "Live WebRTC SFU media router forwarding video streams across participants.",
        ("Real-time video-conferencing SFU nodes requiring maximum network Gbps.", "WebRTC media-relay tier prioritizing link bandwidth and vCPU."),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_cal_19", "fam_cal_19", "easy", "high_network_io", False,
        "Distributed NAT gateway and egress firewall saturating multi-gigabit NICs.",
        ("Cloud egress router fleet prioritizing network_gbps capacity.", "Packet-forwarding firewall tier needing high link bandwidth."),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_cal_20", "fam_cal_20", "easy", "high_network_io", False,
        "NATS JetStream telemetry bus fanning out high-rate pub/sub messages.",
        ("Pub/sub messaging cluster bottlenecked on network_gbps throughput.", "High-fanout event router prioritizing NIC bandwidth."),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_cal_21", "fam_cal_21", "easy", "storage_intensive", False,
        "OpenSearch log-retention nodes storing terabytes of indexed JSON locally.",
        ("Full-text search cluster requiring deep local NVMe storage_gb.", "Log-analytics nodes prioritizing fast local disk capacity."),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_cal_22", "fam_cal_22", "easy", "storage_intensive", False,
        "Cassandra wide-column storage nodes serving high-volume write-ahead logs on NVMe.",
        ("NoSQL storage tier needing large local NVMe capacity and page-cache RAM.", "Distributed Cassandra cluster prioritizing storage_gb."),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_cal_23", "fam_cal_23", "easy", "storage_intensive", False,
        "Private container-registry mirror caching multi-terabyte Docker layers on local SSD.",
        ("Artifact cache server requiring large local storage_gb capacity.", "Container-image mirror nodes prioritizing local disk space."),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_cal_24", "fam_cal_24", "easy", "storage_intensive", False,
        "Git monorepo mirror and LFS cache server needing multi-terabyte local NVMe.",
        ("Source-code mirror nodes requiring high local storage_gb.", "VCS cache tier prioritizing local disk capacity and RAM."),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_cal_25", "fam_cal_25", "medium", None, False,
        "Java Spring Boot monolith needing balanced vCPU and heap memory on on-demand nodes.",
        ("Enterprise JVM backend requiring both strong vCPU and generous RAM.", "Stateful Java API tier balancing compute cores and memory_gb."),
        _w(0.30, 0.315, 0.02, 0.075, 0.055, 0.185, 0.05),
    ),
    (
        "iaas_cal_26", "fam_cal_26", "medium", None, False,
        "PostgreSQL OLTP primary database needing high RAM for shared buffers and fast local NVMe.",
        ("Transactional Postgres node balancing memory_gb with local storage_gb.", "Relational DB primary prioritizing RAM cache and local disk."),
        _w(0.135, 0.33, 0.02, 0.085, 0.245, 0.135, 0.05),
    ),
    (
        "iaas_cal_27", "fam_cal_27", "medium", None, False,
        "High-RPS GraphQL federation gateway needing both vCPU for query planning and high NIC bandwidth.",
        ("API federation tier balancing vCPU cores with network_gbps.", "GraphQL router bottlenecked on CPU parsing and network egress."),
        _w(0.325, 0.135, 0.02, 0.27, 0.05, 0.15, 0.05),
    ),
    (
        "iaas_cal_28", "fam_cal_28", "medium", None, False,
        "Distributed Ray CPU workers running hyperparameter sweeps on preemptible spot instances.",
        ("Spot-based Ray compute pool balancing vCPU throughput with low spot cost.", "Interruptible parallel Python workers prioritizing CPU and spot price."),
        _w(0.305, 0.115, 0.02, 0.06, 0.05, 0.225, 0.225),
    ),
    (
        "iaas_cal_29", "fam_cal_29", "medium", None, False,
        "Multi-GPU vLLM serving cluster with tensor parallelism over high-bandwidth networking.",
        ("Distributed LLM inference nodes needing GPU count and fast network_gbps.", "Tensor-parallel GPU serving fleet with heavy inter-node traffic."),
        _w(0.16, 0.15, 0.25, 0.27, 0.045, 0.075, 0.05),
    ),
    (
        "iaas_cal_30", "fam_cal_30", "medium", None, False,
        "Object-storage gateway (MinIO) caching hot buckets on local NVMe over 25Gbps links.",
        ("S3-compatible MinIO nodes balancing local storage_gb with network_gbps.", "Distributed object-store tier needing fast disk and high NIC bandwidth."),
        _w(0.16, 0.15, 0.02, 0.28, 0.24, 0.10, 0.05),
    ),
    (
        "iaas_cal_31", "fam_cal_31", "medium", None, False,
        "Preemptible Flink batch-reprocessing jobs buffering state on local NVMe at low spot cost.",
        ("Spot-based stream-replay workers needing local storage and cheap spot rates.", "Fault-tolerant Flink backfill nodes balancing disk and spot price."),
        _w(0.14, 0.13, 0.02, 0.07, 0.24, 0.175, 0.225),
    ),
    (
        "iaas_cal_32", "fam_cal_32", "medium", None, False,
        "Non-critical QA Redis cache running on spot instances to keep test infra cheap.",
        ("Staging in-memory cache balancing RAM capacity with spot affordability.", "Preemptible test-env Redis nodes prioritizing memory and spot price."),
        _w(0.155, 0.28, 0.02, 0.055, 0.055, 0.21, 0.225),
    ),
    (
        "iaas_cal_33", "fam_cal_33", "medium", None, False,
        "Video-stitching GPU workers reading raw 4K clips from local NVMe scratch disks.",
        ("CUDA video-editing nodes needing both GPU count and large local storage.", "GPU media pipeline with heavy local NVMe scratch requirements."),
        _w(0.12, 0.18, 0.25, 0.09, 0.235, 0.075, 0.05),
    ),
    (
        "iaas_cal_34", "fam_cal_34", "medium", None, False,
        "In-memory vector-search (HNSW) shard serving embeddings over high-speed network links.",
        ("Vector DB shard needing large RAM for HNSW index and high network_gbps.", "Real-time ANN search node balancing memory and network bandwidth."),
        _w(0.175, 0.30, 0.02, 0.265, 0.055, 0.135, 0.05),
    ),
    (
        "iaas_cal_35", "fam_cal_35", "medium", None, False,
        "LLM fine-tuning node holding large optimizer states in host RAM alongside GPUs.",
        ("DeepSpeed ZeRO-Offload training host needing both GPU count and large RAM.", "Fine-tuning cluster balancing accelerators with high host memory."),
        _w(0.135, 0.33, 0.25, 0.075, 0.05, 0.11, 0.05),
    ),
    (
        "iaas_cal_36", "fam_cal_36", "medium", None, False,
        "Preemptible Kubernetes worker pool for stateless dev microservices on spot VMs.",
        ("Dev/test K8s nodes balancing CPU cores with low spot and on-demand rates.", "Cost-conscious dev cluster mixing vCPU and spot affordability."),
        _w(0.247, 0.101, 0.02, 0.052, 0.05, 0.235, 0.295),
    ),
    (
        "iaas_cal_37", "fam_cal_37", "medium", None, False,
        "Weather-forecasting WRF model needing strong vCPU, ample RAM, and steady on-demand nodes.",
        ("Meteorological simulation cluster weighting CPU cores and memory_gb.", "Numerical weather prediction nodes on reliable on-demand instances."),
        _w(0.36, 0.249, 0.02, 0.077, 0.053, 0.191, 0.05),
    ),
    (
        "iaas_cal_38", "fam_cal_38", "medium", None, False,
        "Preemptible Kafka mirror-maker replicating topics across regions on spot instances.",
        ("Spot-based cross-region log replicator needing high network_gbps and low spot cost.", "Interruptible stream-mirroring nodes balancing NIC bandwidth and spot price."),
        _w(0.18, 0.10, 0.02, 0.25, 0.05, 0.175, 0.225),
    ),
    (
        "iaas_cal_39", "fam_cal_39", "medium", None, False,
        "CPU-heavy Elasticsearch coordinator and ingest pipeline writing to local NVMe.",
        ("Log-parsing and indexing nodes balancing vCPU cores with local storage_gb.", "Ingest-heavy search tier needing compute and local disk."),
        _w(0.285, 0.165, 0.02, 0.09, 0.24, 0.15, 0.05),
    ),
    (
        "iaas_cal_40", "fam_cal_40", "medium", None, False,
        "Hybrid CPU+GPU physics engine for cloud-gaming backend servers.",
        ("Game-physics compute nodes balancing vCPU threads with GPU acceleration.", "Interactive simulation server needing both processor cores and GPUs."),
        _w(0.285, 0.165, 0.25, 0.08, 0.045, 0.125, 0.05),
    ),
    (
        "iaas_cal_41", "fam_cal_41", "medium", None, False,
        "Preemptible GPU batch-embedding pipeline tolerating interruptions for lower cost.",
        ("Spot-tolerant ML embedding jobs balancing GPU count with spot price.", "Checkpointed GPU batch workers mixing accelerators and spot savings."),
        _w(0.14, 0.13, 0.25, 0.06, 0.045, 0.15, 0.225),
    ),
    (
        "iaas_cal_42", "fam_cal_42", "medium", None, False,
        "Multi-tier web-analytics aggregator combining high RAM, decent vCPU, and local NVMe.",
        ("Clickstream aggregation nodes balancing memory, CPU, and local storage.", "Real-time analytics worker with even compute, RAM, and disk needs."),
        _w(0.24, 0.27, 0.02, 0.083, 0.18, 0.157, 0.05),
    ),
    (
        "iaas_cal_43", "fam_cal_43", "medium", None, False,
        "High-throughput API + Redis sidecar nodes requiring strong vCPU, RAM, and NIC bandwidth.",
        ("Edge-compute API nodes balancing CPU, memory, and network_gbps.", "Low-latency microservice tier needing compute, RAM, and link speed."),
        _w(0.267, 0.25, 0.02, 0.203, 0.053, 0.157, 0.05),
    ),
    (
        "iaas_cal_44", "fam_cal_44", "medium", None, False,
        "Distributed build-cache (Bazel remote) serving artifacts from NVMe over fast NICs.",
        ("Remote build-artifact cache balancing storage_gb, network_gbps, and vCPU.", "Bazel cache nodes needing fast local disk and high network egress."),
        _w(0.173, 0.15, 0.02, 0.213, 0.26, 0.134, 0.05),
    ),
    (
        "iaas_cal_45", "fam_cal_45", "medium", None, False,
        "On-demand batch billing-reconciliation service needing reliable CPU and low on-demand cost.",
        ("Non-preemptible overnight billing jobs balancing vCPU and on-demand price.", "Reliable batch settlement workers prioritizing CPU and on-demand rates."),
        _w(0.363, 0.129, 0.02, 0.068, 0.05, 0.215, 0.155),
    ),
    (
        "iaas_cal_46", "fam_cal_46", "medium", None, False,
        "Memory-rich Kafka Streams stateful processor with local RocksDB NVMe state.",
        ("Stateful stream processor needing RAM for caches and local NVMe for RocksDB.", "Kafka Streams nodes balancing memory_gb, storage_gb, and network."),
        _w(0.157, 0.26, 0.02, 0.21, 0.18, 0.123, 0.05),
    ),
    (
        "iaas_cal_47", "fam_cal_47", "medium", None, False,
        "GPU-accelerated medical-imaging segmentation nodes with large host RAM and local DICOM cache.",
        ("Radiology AI inference nodes needing GPUs, host memory, and local NVMe.", "Medical-imaging ML host balancing accelerators, RAM, and disk."),
        _w(0.13, 0.28, 0.25, 0.083, 0.117, 0.09, 0.05),
    ),
    (
        "iaas_cal_48", "fam_cal_48", "medium", None, False,
        "Preemptible log-compression workers reading from local NVMe on cheap spot nodes.",
        ("Spot-based archive-compression fleet balancing storage_gb and spot_usd_hr.", "Interruptible log-archival nodes needing local disk and low spot cost."),
        _w(0.148, 0.11, 0.02, 0.058, 0.164, 0.205, 0.295),
    ),
    (
        "iaas_cal_49", "fam_cal_49", "medium", None, False,
        "High-density Kubernetes ingress + WAF nodes needing vCPU and network bandwidth.",
        ("Web-application firewall tier balancing CPU inspection and NIC Gbps.", "WAF proxy fleet prioritizing network_gbps and vCPU cores."),
        _w(0.325, 0.135, 0.02, 0.27, 0.05, 0.15, 0.05),
    ),
    (
        "iaas_cal_50", "fam_cal_50", "medium", None, False,
        "Balanced general-purpose staging cluster within the standard cloud archetype mix.",
        ("Multi-purpose staging nodes weighting compute, memory, network, and cost.", "General-purpose dev/staging fleet across standard IaaS dimensions."),
        _w(0.20, 0.19, 0.10, 0.14, 0.12, 0.14, 0.11),
    ),
]

_TEST_SPECS: List[RawSplitSpec] = [
    # 30 In-Distribution (ID) test families (fam_test_01 .. fam_test_30)
    (
        "iaas_test_01", "fam_test_01", "easy", "compute_heavy", False,
        "Parallel Rust and LLVM compiler farm where wall-clock time scales linearly with virtual processor threads and we cannot risk spot eviction.",
        ("Dedicated Rust/LLVM build cluster requiring maximum vCPU and on-demand reliability.", "CPU-bound compiler fleet prioritizing processor threads and steady on-demand cost."),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_test_02", "fam_test_02", "easy", "memory_optimized", False,
        "Keeping a 200 GB knowledge graph resident without swapping to disk so graph traversals stay sub-millisecond.",
        ("Large in-memory knowledge-graph engine requiring high RAM capacity.", "Memory-bound graph server avoiding disk paging with steady on-demand pricing."),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_test_03", "fam_test_03", "easy", "gpu_accelerated", False,
        "Multimodal embedding extraction pipeline running ViT-Huge models across multiple GPUs.",
        ("CUDA vision-embedding cluster prioritizing gpu_count and host memory.", "Multi-GPU feature-extraction nodes for large transformer models."),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_test_04", "fam_test_04", "easy", "low_cost_batch", False,
        "Preemptible video transcoding worker pool minimizing spot hourly spend with modest vCPU capacity.",
        ("Spot-based media transcoding fleet optimizing for lowest hourly price.", "Interruptible video-encoding batch jobs prioritizing spot_usd_hr."),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_test_05", "fam_test_05", "easy", "high_network_io", False,
        "Edge CDN origin shield saturating NIC links while fanning out live telemetry streams to downstream consumers.",
        ("High-bandwidth stream fan-out proxy prioritizing network_gbps.", "CDN origin-shield nodes bottlenecked on NIC throughput."),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_test_06", "fam_test_06", "easy", "storage_intensive", False,
        "Local ClickHouse analytics shard storing multi-terabyte event tables on fast NVMe disks.",
        ("ClickHouse local-disk cluster requiring deep storage_gb capacity.", "Columnar analytics nodes prioritizing local NVMe storage and RAM."),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_test_07", "fam_test_07", "easy", "compute_heavy", False,
        "High-frequency options-pricing Monte Carlo workers needing raw vCPU cores on on-demand nodes.",
        ("Financial pricing engine scaling with vCPU count and predictable on-demand rates.", "CPU-intensive derivatives simulation cluster."),
        _w(0.45, 0.15, 0.02, 0.08, 0.05, 0.20, 0.05),
    ),
    (
        "iaas_test_08", "fam_test_08", "easy", "memory_optimized", False,
        "SAP HANA in-memory database tier requiring large RAM and non-preemptible uptime.",
        ("Enterprise in-memory DB cluster prioritizing memory_gb capacity.", "HANA analytics host needing high physical RAM and on-demand stability."),
        _w(0.15, 0.48, 0.02, 0.07, 0.06, 0.17, 0.05),
    ),
    (
        "iaas_test_09", "fam_test_09", "easy", "gpu_accelerated", False,
        "Protein structure prediction (AlphaFold) inference fleet requiring multi-GPU nodes.",
        ("CUDA structural-biology inference nodes prioritizing gpu_count.", "Bio-ML accelerator cluster needing multiple GPUs and host memory."),
        _w(0.12, 0.18, 0.48, 0.08, 0.04, 0.05, 0.05),
    ),
    (
        "iaas_test_10", "fam_test_10", "easy", "low_cost_batch", False,
        "Nightly synthetic-data generation jobs running on checkpointed spot instances.",
        ("Preemptible data-generation workers optimizing for cheap spot_usd_hr.", "Fault-tolerant nightly batch jobs minimizing hourly compute cost."),
        _w(0.16, 0.08, 0.02, 0.04, 0.05, 0.25, 0.40),
    ),
    (
        "iaas_test_11", "fam_test_11", "easy", "high_network_io", False,
        "Global Anycast BGP/GRE tunnel concentrator bottlenecked on network Gbps.",
        ("High-throughput packet-tunneling router prioritizing network_gbps.", "Core network-transit nodes needing maximum NIC bandwidth."),
        _w(0.20, 0.12, 0.02, 0.46, 0.05, 0.10, 0.05),
    ),
    (
        "iaas_test_12", "fam_test_12", "easy", "storage_intensive", False,
        "VictoriaMetrics long-term time-series storage nodes backed by large local NVMe.",
        ("Metrics archival cluster requiring deep local storage_gb.", "Time-series DB nodes prioritizing fast local disk capacity."),
        _w(0.12, 0.18, 0.02, 0.10, 0.43, 0.10, 0.05),
    ),
    (
        "iaas_test_13", "fam_test_13", "medium", None, False,
        "Presto/Trino coordinator and worker fleet balancing vCPU execution with in-memory hash joins.",
        ("Distributed SQL query engine needing both high vCPU and generous RAM.", "Trino analytics cluster splitting weight between CPU and memory."),
        _w(0.30, 0.315, 0.02, 0.075, 0.055, 0.185, 0.05),
    ),
    (
        "iaas_test_14", "fam_test_14", "medium", None, False,
        "High-throughput MQTT IoT broker handling TLS handshakes and massive fan-in network traffic.",
        ("IoT messaging gateway needing strong vCPU and high network_gbps.", "Connected-device broker balancing CPU crypto with link bandwidth."),
        _w(0.325, 0.135, 0.02, 0.27, 0.05, 0.15, 0.05),
    ),
    (
        "iaas_test_15", "fam_test_15", "medium", None, False,
        "RocksDB-backed stateful microservice holding hot indexes in RAM and SSTables on local NVMe.",
        ("Embedded-DB service needing both large memory_gb and deep local storage.", "Stateful backend balancing RAM cache with local NVMe capacity."),
        _w(0.135, 0.33, 0.02, 0.085, 0.245, 0.135, 0.05),
    ),
    (
        "iaas_test_16", "fam_test_16", "medium", None, False,
        "Preemptible LIDAR point-cloud meshing workers balancing vCPU speed with low spot cost.",
        ("Spot-based 3D geometry batch workers prioritizing CPU cores and spot price.", "Interruptible point-cloud processing nodes optimizing CPU and spot cost."),
        _w(0.305, 0.115, 0.02, 0.06, 0.05, 0.225, 0.225),
    ),
    (
        "iaas_test_17", "fam_test_17", "medium", None, False,
        "Distributed PyTorch DDP training nodes saturating RDMA/NIC links during gradient all-reduce.",
        ("Multi-node GPU training cluster needing high gpu_count and network_gbps.", "Distributed deep-learning nodes with heavy inter-node network traffic."),
        _w(0.16, 0.15, 0.25, 0.27, 0.045, 0.075, 0.05),
    ),
    (
        "iaas_test_18", "fam_test_18", "medium", None, False,
        "Ceph-over-NVMe storage gateway serving block volumes over 25Gbps+ interfaces.",
        ("Distributed block-storage router balancing local storage_gb with network_gbps.", "NVMe-oF storage nodes needing fast local disk and high NIC bandwidth."),
        _w(0.16, 0.15, 0.02, 0.28, 0.24, 0.10, 0.05),
    ),
    (
        "iaas_test_19", "fam_test_19", "medium", None, False,
        "Preemptible Hadoop/Spark batch ETL buffering intermediate spills on local NVMe at low spot cost.",
        ("Spot-fleet ETL workers needing local scratch storage and cheap spot rates.", "Checkpointed batch shuffle nodes balancing disk and spot price."),
        _w(0.14, 0.13, 0.02, 0.07, 0.24, 0.175, 0.225),
    ),
    (
        "iaas_test_20", "fam_test_20", "medium", None, False,
        "Ephemeral integration-test in-memory cache running on preemptible spot instances.",
        ("CI-environment Redis nodes balancing RAM capacity with spot savings.", "Preemptible test cache prioritizing memory_gb and low spot cost."),
        _w(0.155, 0.28, 0.02, 0.055, 0.055, 0.21, 0.225),
    ),
    (
        "iaas_test_21", "fam_test_21", "medium", None, False,
        "GPU-accelerated audio-synthesis workers reading large voice-bank datasets from local NVMe.",
        ("Neural TTS batch nodes needing both GPU accelerators and local storage.", "CUDA speech-synthesis host with heavy local dataset cache."),
        _w(0.12, 0.18, 0.25, 0.09, 0.235, 0.075, 0.05),
    ),
    (
        "iaas_test_22", "fam_test_22", "medium", None, False,
        "Real-time ad-bidding feature cache serving user vectors over high-speed NICs.",
        ("Ad-tech feature server needing large memory_gb and high network_gbps.", "Low-latency bidding cache balancing RAM and link bandwidth."),
        _w(0.175, 0.30, 0.02, 0.265, 0.055, 0.135, 0.05),
    ),
    (
        "iaas_test_23", "fam_test_23", "medium", None, False,
        "Multi-modal RAG indexing host holding dense embeddings in RAM while running GPU encoders.",
        ("RAG ingestion node balancing GPU count with large host memory_gb.", "Vector-indexing GPU host needing accelerators and generous RAM."),
        _w(0.135, 0.33, 0.25, 0.075, 0.05, 0.11, 0.05),
    ),
    (
        "iaas_test_24", "fam_test_24", "medium", None, False,
        "Spot-based continuous load-testing generators needing modest CPU and very low hourly cost.",
        ("Preemptible load-gen workers balancing vCPU with cheap spot and on-demand prices.", "Cost-optimized stress-test fleet prioritizing spot affordability."),
        _w(0.247, 0.101, 0.02, 0.052, 0.05, 0.235, 0.295),
    ),
    (
        "iaas_test_25", "fam_test_25", "medium", None, False,
        "Finite-element structural solver needing high vCPU, ample RAM, and steady on-demand nodes.",
        ("FEA engineering simulation cluster weighting CPU cores and memory_gb.", "Compute-and-memory-heavy CAD solver on reliable on-demand hosts."),
        _w(0.36, 0.249, 0.02, 0.077, 0.053, 0.191, 0.05),
    ),
    (
        "iaas_test_26", "fam_test_26", "medium", None, False,
        "Preemptible log-shipper fleet forwarding compressed streams over high-bandwidth NICs.",
        ("Spot-based telemetry forwarders needing high network_gbps and low spot cost.", "Interruptible log-relay nodes balancing NIC speed and spot price."),
        _w(0.18, 0.10, 0.02, 0.25, 0.05, 0.175, 0.225),
    ),
    (
        "iaas_test_27", "fam_test_27", "medium", None, False,
        "CPU-heavy Parquet-to-Iceberg compaction workers writing to local NVMe scratch.",
        ("Lakehouse compaction nodes balancing vCPU cores with local storage_gb.", "Data-lake maintenance workers needing compute and local disk."),
        _w(0.285, 0.165, 0.02, 0.09, 0.24, 0.15, 0.05),
    ),
    (
        "iaas_test_28", "fam_test_28", "medium", None, False,
        "Cloud-rendering preview nodes combining multi-core CPU scene prep with GPU shading.",
        ("Hybrid CPU+GPU rendering nodes balancing vCPU threads with gpu_count.", "3D look-dev server needing both processor cores and GPUs."),
        _w(0.285, 0.165, 0.25, 0.08, 0.045, 0.125, 0.05),
    ),
    (
        "iaas_test_29", "fam_test_29", "medium", None, False,
        "Preemptible GPU batch-OCR pipeline tolerating spot interruptions for lower spend.",
        ("Spot-tolerant document-OCR workers balancing GPU count with spot price.", "Checkpointed GPU vision batch nodes mixing accelerators and spot savings."),
        _w(0.14, 0.13, 0.25, 0.06, 0.045, 0.15, 0.225),
    ),
    (
        "iaas_test_30", "fam_test_30", "medium", None, False,
        "Distributed log-aggregation tier balancing RAM buffers, vCPU parsing, and local NVMe.",
        ("Observability collector nodes balancing memory, CPU, and local storage.", "Telemetry ingestion tier with even compute, RAM, and disk needs."),
        _w(0.24, 0.27, 0.02, 0.083, 0.18, 0.157, 0.05),
    ),
    # 20 Human-Authored OOD Hard tasks (fam_test_31 .. fam_test_50, is_ood=True)
    # Every weight vector below lies strictly outside the convex hull of the 6 seen archetypes.
    (
        "iaas_test_31", "fam_test_31", "hard", None, True,
        "Strict startup budget: run medium-sized LLM batch inference on spot GPUs, balancing GPU count, sufficient host RAM, and ultra-low spot price.",
        ("Cost-capped spot GPU inference for LLMs needing accelerators, host memory, and cheap spot rates.", "Preemptible LLM batch serving prioritizing GPU count, spot_usd_hr, and RAM."),
        _w(0.06, 0.22, 0.34, 0.04, 0.04, 0.05, 0.25),
    ),
    (
        "iaas_test_32", "fam_test_32", "hard", None, True,
        "Real-time distributed feature store serving ML embeddings over 25+ Gbps links while holding hot tensors in RAM and keeping on-demand cost controlled.",
        ("High-bandwidth in-memory embedding store requiring fast NICs, large RAM, and steady on-demand rates.", "Low-latency feature server balancing memory_gb, network_gbps, and on-demand price."),
        _w(0.10, 0.30, 0.02, 0.30, 0.08, 0.18, 0.02),
    ),
    (
        "iaas_test_33", "fam_test_33", "hard", None, True,
        "Preemptible petabyte-scale Spark shuffle workers needing high local NVMe disk, fast network for shuffles, and cheap spot rates.",
        ("Spot-based Spark shuffle fleet prioritizing local NVMe, high NIC bandwidth, and low spot price.", "Interruptible petabyte ETL nodes needing storage_gb, network_gbps, and spot savings."),
        _w(0.10, 0.10, 0.02, 0.24, 0.26, 0.04, 0.24),
    ),
    (
        "iaas_test_34", "fam_test_34", "hard", None, True,
        "Synchronous multi-tenant SaaS API tier requiring strong vCPU throughput, generous RAM, and predictable non-preemptible pricing.",
        ("Non-preemptible SaaS backend needing high vCPU, ample RAM, and strict on-demand cost control.", "Multi-tenant API nodes prioritizing compute cores, memory_gb, and on-demand pricing."),
        _w(0.30, 0.28, 0.02, 0.10, 0.04, 0.24, 0.02),
    ),
    (
        "iaas_test_35", "fam_test_35", "hard", None, True,
        "Autonomous-driving sensor replay pipeline streaming raw LiDAR from local NVMe into multiple GPUs over high-bandwidth interconnects.",
        ("AV LiDAR replay host needing multi-GPU compute, fast NICs, and deep local NVMe storage.", "Sensor-fusion training nodes balancing gpu_count, network_gbps, and storage_gb."),
        _w(0.08, 0.12, 0.30, 0.22, 0.22, 0.04, 0.02),
    ),
    (
        "iaas_test_36", "fam_test_36", "hard", None, True,
        "Budget-capped bioinformatics assembly: needs huge RAM for de Bruijn graphs and decent vCPU, but must run on spot instances to stay under grant budget.",
        ("Grant-limited genome assembler requiring massive RAM, solid vCPU, and ultra-cheap spot pricing.", "Spot-based de Bruijn graph assembly prioritizing memory_gb, spot_usd_hr, and vCPU."),
        _w(0.18, 0.36, 0.02, 0.04, 0.10, 0.04, 0.26),
    ),
    (
        "iaas_test_37", "fam_test_37", "hard", None, True,
        "Low-latency HFT market-data feed handler needing fast network NICs, high single-node vCPU, local NVMe tick logging, and zero spot eviction risk.",
        ("Financial tick-feed handler requiring top NIC speed, strong vCPU, and local NVMe logging.", "Ultra-low-latency market-data node prioritizing network_gbps, vcpu, and storage_gb."),
        _w(0.26, 0.12, 0.02, 0.32, 0.16, 0.10, 0.02),
    ),
    (
        "iaas_test_38", "fam_test_38", "hard", None, True,
        "Extreme spot-only stateless fuzzing swarm where every single dollar of spot spend dominates all hardware specs.",
        ("Ultra-frugal spot-only batch swarm caring almost exclusively about rock-bottom spot_usd_hr.", "Preemptible micro-worker fleet minimizing spot hourly price above all else."),
        _w(0.10, 0.05, 0.01, 0.04, 0.04, 0.20, 0.56),
    ),
    (
        "iaas_test_39", "fam_test_39", "hard", None, True,
        "Dedicated frontier-model 8-GPU training node where raw accelerator count dominates every other hardware dimension.",
        ("Maximum-density multi-GPU training host prioritizing gpu_count above all else.", "Frontier-scale CUDA node where accelerator count outweighs CPU, disk, and cost."),
        _w(0.08, 0.14, 0.62, 0.08, 0.02, 0.04, 0.02),
    ),
    (
        "iaas_test_40", "fam_test_40", "hard", None, True,
        "Bare-metal-equivalent CPU-only HPC prime-number sieve where raw vCPU thread count is paramount.",
        ("Pure CPU-bound mathematical sieve prioritizing vcpu count above memory, disk, or network.", "Single-purpose compute-extreme nodes maximizing virtual processor cores."),
        _w(0.60, 0.10, 0.01, 0.05, 0.04, 0.18, 0.02),
    ),
    (
        "iaas_test_41", "fam_test_41", "hard", None, True,
        "Ultra-dense in-memory genome-index server requiring extreme physical RAM capacity with minimal CPU or disk.",
        ("Memory-extreme bio-index host prioritizing memory_gb far beyond standard archetypes.", "RAM-dominated lookup server needing maximum gigabytes of memory per node."),
        _w(0.08, 0.62, 0.01, 0.05, 0.04, 0.18, 0.02),
    ),
    (
        "iaas_test_42", "fam_test_42", "hard", None, True,
        "100-Gbps packet-capture and DDoS scrubbing appliance bottlenecked almost exclusively on NIC bandwidth.",
        ("Line-rate DDoS mitigation node prioritizing network_gbps above all other specs.", "Extreme-bandwidth packet-scrubbing gateway dominated by link speed."),
        _w(0.14, 0.08, 0.01, 0.60, 0.04, 0.11, 0.02),
    ),
    (
        "iaas_test_43", "fam_test_43", "hard", None, True,
        "Petabyte-scale local-NVMe cold-archive staging vault prioritizing raw local disk capacity above all else.",
        ("Storage-extreme archival staging node maximizing local storage_gb.", "Massive local-disk vault where NVMe capacity dominates CPU, RAM, and network."),
        _w(0.08, 0.12, 0.01, 0.08, 0.58, 0.11, 0.02),
    ),
    (
        "iaas_test_44", "fam_test_44", "hard", None, True,
        "Strict compliance-bound financial ledger requiring non-preemptible on-demand instances at the lowest possible on-demand rate.",
        ("Zero-spot regulatory ledger optimizing aggressively for lowest on_demand_usd_hr.", "Always-on compliance microservice minimizing guaranteed on-demand hourly spend."),
        _w(0.18, 0.14, 0.01, 0.08, 0.06, 0.51, 0.02),
    ),
    (
        "iaas_test_45", "fam_test_45", "hard", None, True,
        "Checkpointed spot-GPU hyperparameter search needing high GPU density and ultra-low spot pricing simultaneously.",
        ("Preemptible AutoML GPU sweep balancing maximum gpu_count with aggressive spot_usd_hr savings.", "Spot-only multi-GPU training workers optimizing accelerators and spot cost."),
        _w(0.06, 0.10, 0.40, 0.04, 0.02, 0.03, 0.35),
    ),
    (
        "iaas_test_46", "fam_test_46", "hard", None, True,
        "Spot-based high-bandwidth web-scraping proxy farm needing massive NIC egress and rock-bottom spot rates.",
        ("Preemptible proxy-egress fleet combining high network_gbps with ultra-low spot_usd_hr.", "Interruptible data-collection routers prioritizing link bandwidth and spot price."),
        _w(0.10, 0.06, 0.01, 0.36, 0.04, 0.05, 0.38),
    ),
    (
        "iaas_test_47", "fam_test_47", "hard", None, True,
        "Spot-based local-NVMe video-proxy cache needing huge local disk and very cheap spot pricing.",
        ("Preemptible media-scratch cache balancing massive storage_gb with low spot_usd_hr.", "Fault-tolerant NVMe cache nodes prioritizing local disk capacity and spot savings."),
        _w(0.08, 0.08, 0.01, 0.08, 0.36, 0.04, 0.35),
    ),
    (
        "iaas_test_48", "fam_test_48", "hard", None, True,
        "Zero-spot, high-vCPU, low-on-demand-cost SaaS worker pool rejecting spot instances completely.",
        ("On-demand-only CPU worker tier maximizing vCPU and minimizing on_demand_usd_hr.", "Non-preemptible compute fleet balancing processor cores with guaranteed on-demand price."),
        _w(0.38, 0.10, 0.01, 0.06, 0.04, 0.39, 0.02),
    ),
    (
        "iaas_test_49", "fam_test_49", "hard", None, True,
        "Distributed GPU-to-GPU RDMA inference mesh needing extreme GPU count and extreme network bandwidth with zero spot usage.",
        ("Multi-node tensor-parallel inference cluster prioritizing gpu_count and network_gbps.", "RDMA-linked GPU serving nodes where accelerators and NIC speed dominate."),
        _w(0.08, 0.10, 0.38, 0.34, 0.02, 0.06, 0.02),
    ),
    (
        "iaas_test_50", "fam_test_50", "hard", None, True,
        "Preemptible CPU-heavy Monte Carlo sweep with minimal RAM/disk, caring only about vCPU cores and spot price.",
        ("Spot-based CPU simulation swarm prioritizing raw vcpu and cheap spot_usd_hr.", "Interruptible compute-only batch jobs maximizing cores per spot dollar."),
        _w(0.36, 0.06, 0.01, 0.04, 0.03, 0.10, 0.40),
    ),
]


def _validate_raw_specs() -> None:
    seen_keys: set[str] = set()
    split_families: Dict[str, set[str]] = {}
    for split_name, specs in (("train", _TRAIN_SPECS), ("cal", _CAL_SPECS), ("test", _TEST_SPECS)):
        fams: set[str] = set()
        for task_key, family_id, _tier, _arch, is_ood, _desc, paraphrases, weights in specs:
            if task_key in seen_keys:
                raise ValueError(f"Duplicate task_key {task_key}")
            seen_keys.add(task_key)
            if not family_id:
                raise ValueError(f"{task_key}: empty family_id")
            fams.add(family_id)
            if split_name != "test" and is_ood:
                raise ValueError(f"{task_key}: is_ood=True is only allowed in 'test'")
            if len(paraphrases) < 1:
                raise ValueError(f"{task_key}: must have at least 1 paraphrase")
            if set(weights.keys()) != set(CLOUD_IAAS_ATTRIBUTE_COLUMNS):
                raise ValueError(f"{task_key}: invalid weight keys")
            if abs(sum(weights.values()) - 1.0) > 1e-6:
                raise ValueError(f"{task_key}: weights must sum to 1.0")
        split_families[split_name] = fams

    if not split_families["train"].isdisjoint(split_families["cal"]):
        raise ValueError("train and cal family_ids overlap")
    if not split_families["cal"].isdisjoint(split_families["test"]):
        raise ValueError("cal and test family_ids overlap")
    if not split_families["train"].isdisjoint(split_families["test"]):
        raise ValueError("train and test family_ids overlap")


_validate_raw_specs()
