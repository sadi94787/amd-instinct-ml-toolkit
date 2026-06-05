"""
Model serving optimization for AMD Instinct GPUs.

Generates optimized configurations for vLLM and SGLang serving frameworks
on AMD Instinct GPUs (MI300X, MI250X, etc.).
"""

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict

from .utils import AMD_GPU_ARCHITECTURES

logger = logging.getLogger(__name__)


@dataclass
class VLLMConfig:
    """vLLM serving configuration."""

    # Model settings
    model: str = ""
    dtype: str = "bfloat16"
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    max_model_len: int = 4096
    quantization: str = ""

    # Memory settings
    gpu_memory_utilization: float = 0.90
    max_num_batched_tokens: int = 8192
    max_num_seqs: int = 256
    max_paddings: int = 256
    swap_space: int = 4  # GB

    # Performance settings
    enforce_eager: bool = False
    enable_chunked_prefill: bool = True
    use_v2_block_manager: bool = True
    num_scheduler_steps: int = 8
    scheduling_policy: str = "fcfs"

    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str = ""
    served_model_name: str = ""
    trust_remote_code: bool = False

    # AMD-specific
    distributed_executor_backend: str = "mp"
    disable_log_stats: bool = False
    disable_log_requests: bool = False

    def to_cli_args(self) -> List[str]:
        """Convert to vLLM CLI arguments."""
        args = [
            f"--model={self.model}",
            f"--dtype={self.dtype}",
            f"--tensor-parallel-size={self.tensor_parallel_size}",
            f"--max-model-len={self.max_model_len}",
            f"--gpu-memory-utilization={self.gpu_memory_utilization}",
            f"--max-num-batched-tokens={self.max_num_batched_tokens}",
            f"--max-num-seqs={self.max_num_seqs}",
            f"--swap-space={self.swap_space}",
            f"--host={self.host}",
            f"--port={self.port}",
            f"--distributed-executor-backend={self.distributed_executor_backend}",
        ]

        if self.pipeline_parallel_size > 1:
            args.append(f"--pipeline-parallel-size={self.pipeline_parallel_size}")
        if self.quantization:
            args.append(f"--quantization={self.quantization}")
        if self.enable_chunked_prefill:
            args.append("--enable-chunked-prefill")
        if self.use_v2_block_manager:
            args.append("--use-v2-block-manager")
        if self.enforce_eager:
            args.append("--enforce-eager")
        if self.trust_remote_code:
            args.append("--trust-remote-code")
        if self.served_model_name:
            args.append(f"--served-model-name={self.served_model_name}")
        if self.api_key:
            args.append(f"--api-key={self.api_key}")
        if self.disable_log_stats:
            args.append("--disable-log-stats")
        if self.disable_log_requests:
            args.append("--disable-log-requests")

        return args

    def to_command(self) -> str:
        """Generate complete vLLM server command."""
        args = " \\\n    ".join(self.to_cli_args())
        return f"python -m vllm.entrypoints.openai.api_server \\\n    {args}"

    def to_docker_command(self, image: str = "rocm/vllm:latest") -> str:
        """Generate Docker run command for vLLM."""
        args = " ".join(self.to_cli_args())
        return (
            f"docker run --rm -it \\\n"
            f"    --device=/dev/kfd --device=/dev/dri \\\n"
            f"    --group-add video --shm-size=64G \\\n"
            f"    -v $HOME/models:/models \\\n"
            f"    -e HSA_OVERRIDE_GFX_VERSION=11.0.0 \\\n"
            f"    -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \\\n"
            f"    -p {self.port}:{self.port} \\\n"
            f"    {image} \\\n"
            f"    {args}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class SGLangConfig:
    """SGLang serving configuration."""

    # Model settings
    model_path: str = ""
    tokenizer_path: str = ""
    dtype: str = "bfloat16"
    tp_size: int = 1
    dp_size: int = 1
    max_model_len: int = 4096
    quantization: str = ""

    # Performance settings
    mem_fraction_static: float = 0.88
    max_running_requests: int = 256
    max_total_tokens: int = 8192
    schedule_policy: str = "fcfs"
    schedule_conservativeness: float = 1.0

    # Chunked prefill
    chunked_prefill_size: int = 4096
    enable_chunked_prefill: bool = True

    # Server settings
    host: str = "0.0.0.0"
    port: int = 30000
    api_key: str = ""

    # AMD-specific
    disable_flashinfer: bool = False
    disable_radix_cache: bool = False
    attention_backend: str = "triton"

    def to_cli_args(self) -> List[str]:
        """Convert to SGLang CLI arguments."""
        args = [
            f"--model-path={self.model_path}",
            f"--dtype={self.dtype}",
            f"--tp-size={self.tp_size}",
            f"--max-model-len={self.max_model_len}",
            f"--mem-fraction-static={self.mem_fraction_static}",
            f"--max-running-requests={self.max_running_requests}",
            f"--max-total-tokens={self.max_total_tokens}",
            f"--host={self.host}",
            f"--port={self.port}",
        ]

        if self.dp_size > 1:
            args.append(f"--dp-size={self.dp_size}")
        if self.quantization:
            args.append(f"--quantization={self.quantization}")
        if self.tokenizer_path:
            args.append(f"--tokenizer-path={self.tokenizer_path}")
        if self.enable_chunked_prefill:
            args.append(f"--chunked-prefill-size={self.chunked_prefill_size}")
        if self.disable_flashinfer:
            args.append("--disable-flashinfer")
        if self.disable_radix_cache:
            args.append("--disable-radix-cache")
        if self.attention_backend:
            args.append(f"--attention-backend={self.attention_backend}")
        if self.api_key:
            args.append(f"--api-key={self.api_key}")

        return args

    def to_command(self) -> str:
        """Generate complete SGLang server command."""
        args = " \\\n    ".join(self.to_cli_args())
        return f"python -m sglang.launch_server \\\n    {args}"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


@dataclass
class ServingBenchmark:
    """Results from a serving benchmark."""

    model: str = ""
    framework: str = "vllm"
    concurrency: int = 1
    input_tokens: int = 0
    output_tokens: int = 0

    # Latency
    ttft_ms: float = 0.0  # Time to first token
    tpot_ms: float = 0.0  # Time per output token
    e2e_latency_ms: float = 0.0  # End-to-end latency

    # Throughput
    requests_per_second: float = 0.0
    input_tokens_per_second: float = 0.0
    output_tokens_per_second: float = 0.0
    total_tokens_per_second: float = 0.0

    # Resource usage
    gpu_utilization_pct: float = 0.0
    memory_used_gb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ServingOptimizer:
    """Generate and optimize serving configurations for AMD GPUs."""

    def __init__(self, gpu_model: str = "MI300X", num_gpus: int = 1):
        self.gpu_model = gpu_model.upper()
        self.num_gpus = num_gpus
        self._specs = AMD_GPU_ARCHITECTURES.get(self.gpu_model, {})

    def generate_vllm_config(
        self,
        model: str,
        max_model_len: int = 4096,
        target_latency_ms: float = 100.0,
        target_throughput: float = 1000.0,
        quantization: str = "",
    ) -> VLLMConfig:
        """Generate optimized vLLM configuration."""
        config = VLLMConfig(
            model=model,
            tensor_parallel_size=self.num_gpus,
            max_model_len=max_model_len,
            quantization=quantization,
        )

        # GPU-specific tuning
        if self.gpu_model == "MI300X":
            config.dtype = "bfloat16"
            config.gpu_memory_utilization = 0.92
            config.max_num_batched_tokens = 8192
            config.max_num_seqs = 256
            config.enable_chunked_prefill = True
            config.use_v2_block_manager = True
            config.num_scheduler_steps = 8
            config.enforce_eager = False
        elif self.gpu_model in ("MI250X", "MI250"):
            config.dtype = "float16"
            config.gpu_memory_utilization = 0.85
            config.max_num_batched_tokens = 4096
            config.max_num_seqs = 128
        elif self.gpu_model in ("MI210", "MI100"):
            config.dtype = "float16"
            config.gpu_memory_utilization = 0.80
            config.max_num_batched_tokens = 2048
            config.max_num_seqs = 64

        # Multi-GPU settings
        if self.num_gpus > 1:
            config.distributed_executor_backend = "mp"

        return config

    def generate_sglang_config(
        self,
        model: str,
        max_model_len: int = 4096,
        quantization: str = "",
    ) -> SGLangConfig:
        """Generate optimized SGLang configuration."""
        config = SGLangConfig(
            model_path=model,
            tp_size=self.num_gpus,
            max_model_len=max_model_len,
            quantization=quantization,
        )

        if self.gpu_model == "MI300X":
            config.dtype = "bfloat16"
            config.mem_fraction_static = 0.88
            config.max_running_requests = 256
            config.max_total_tokens = 8192
            config.enable_chunked_prefill = True
            config.chunked_prefill_size = 4096
            config.attention_backend = "triton"
        elif self.gpu_model in ("MI250X", "MI250"):
            config.dtype = "float16"
            config.mem_fraction_static = 0.82
            config.max_running_requests = 128
            config.max_total_tokens = 4096

        return config

    def estimate_max_batch_size(
        self,
        model_params_b: float,
        sequence_length: int = 2048,
        precision: str = "bf16",
    ) -> int:
        """Estimate maximum batch size for a model."""
        vram_gb = self._specs.get("vram_gb", 192) * self.num_gpus
        bytes_per_param = 2 if precision in ("bf16", "fp16") else 4

        # Model weight memory
        model_memory_gb = model_params_b * 1e9 * bytes_per_param / 1e9

        # Available for KV cache
        available_gb = (vram_gb * 0.9) - model_memory_gb

        # KV cache per sequence (rough estimate)
        # 2 (K+V) * num_layers * hidden_dim * seq_len * bytes
        hidden_dim = int((model_params_b / 0.03) ** 0.5)  # Rough estimate
        kv_per_seq_gb = (2 * 32 * hidden_dim * sequence_length * bytes_per_param) / 1e9

        max_batch = int(available_gb / kv_per_seq_gb) if kv_per_seq_gb > 0 else 1
        return max(1, min(max_batch, 512))

    def generate_nginx_config(
        self,
        backend_port: int = 8000,
        num_workers: int = 4,
    ) -> str:
        """Generate nginx reverse proxy configuration for load balancing."""
        return f"""worker_processes {num_workers};

events {{
    worker_connections 1024;
}}

http {{
    upstream vllm_backend {{
        least_conn;
        server 127.0.0.1:{backend_port};
        # Add more backends for load balancing:
        # server 127.0.0.1:{backend_port + 1};
        # server 127.0.0.1:{backend_port + 2};
    }}

    server {{
        listen 80;
        server_name _;

        location / {{
            proxy_pass http://vllm_backend;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_read_timeout 300s;
            proxy_send_timeout 300s;
            client_max_body_size 10m;
        }}

        location /health {{
            proxy_pass http://vllm_backend/health;
        }}
    }}
}}"""

    def generate_benchmark_script(
        self,
        model: str,
        url: str = "http://localhost:8000",
        concurrency_levels: Optional[List[int]] = None,
    ) -> str:
        """Generate a benchmark script for serving performance testing."""
        if concurrency_levels is None:
            concurrency_levels = [1, 2, 4, 8, 16, 32, 64, 128]

        concurrency_str = " ".join(str(c) for c in concurrency_levels)

        return f"""#!/bin/bash
# AMD Instinct ML Toolkit - Serving Benchmark Script
# Model: {model}
# GPU: {self.gpu_model} x {self.num_gpus}

set -e

MODEL="{model}"
URL="{url}"
CONCURRENCY_LEVELS=({concurrency_str})
OUTPUT_DIR="benchmark_results/$(date +%Y%m%d_%H%M%S)"

mkdir -p "$OUTPUT_DIR"

echo "============================================="
echo "  vLLM Serving Benchmark"
echo "  Model: $MODEL"
echo "  URL: $URL"
echo "  GPU: {self.gpu_model} x {self.num_gpus}"
echo "============================================="

for CONCURRENCY in "${{CONCURRENCY_LEVELS[@]}}"; do
    echo ""
    echo "--- Concurrency: $CONCURRENCY ---"

    python -m vllm.entrypoints.openai.benchmark \\
        --backend openai \\
        --base-url "$URL" \\
        --model "$MODEL" \\
        --dataset-name sharegpt \\
        --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \\
        --num-prompts $((CONCURRENCY * 10)) \\
        --request-rate $CONCURRENCY \\
        --concurrency $CONCURRENCY \\
        --save-result \\
        --result-dir "$OUTPUT_DIR" \\
        2>&1 | tee "$OUTPUT_DIR/bench_c${{CONCURRENCY}}.log"

    echo "Results saved to $OUTPUT_DIR/bench_c${{CONCURRENCY}}.log"
done

echo ""
echo "============================================="
echo "  Benchmark Complete"
echo "  Results: $OUTPUT_DIR"
echo "============================================="
"""

    def get_serving_recommendations(
        self,
        model_params_b: float,
        target_use_case: str = "balanced",
    ) -> Dict[str, Any]:
        """Get serving configuration recommendations."""
        vram_gb = self._specs.get("vram_gb", 192) * self.num_gpus

        recommendations: Dict[str, Any] = {
            "gpu": self.gpu_model,
            "num_gpus": self.num_gpus,
            "total_vram_gb": vram_gb,
            "model_params_b": model_params_b,
            "target": target_use_case,
            "configs": {},
        }

        # Determine quantization
        model_memory_fp16 = model_params_b * 2  # GB
        if model_memory_fp16 > vram_gb * 0.9:
            recommendations["quantization"] = "awq"
            recommendations["note"] = "Model requires quantization to fit in memory"
        else:
            recommendations["quantization"] = "none"

        # Generate configs based on use case
        if target_use_case == "latency":
            recommendations["configs"]["vllm"] = {
                "tensor_parallel_size": self.num_gpus,
                "gpu_memory_utilization": 0.90,
                "max_num_seqs": 64,
                "max_num_batched_tokens": 4096,
                "enable_chunked_prefill": True,
                "enforce_eager": False,
            }
        elif target_use_case == "throughput":
            recommendations["configs"]["vllm"] = {
                "tensor_parallel_size": self.num_gpus,
                "gpu_memory_utilization": 0.95,
                "max_num_seqs": 256,
                "max_num_batched_tokens": 16384,
                "enable_chunked_prefill": True,
                "enforce_eager": False,
            }
        else:  # balanced
            recommendations["configs"]["vllm"] = {
                "tensor_parallel_size": self.num_gpus,
                "gpu_memory_utilization": 0.92,
                "max_num_seqs": 128,
                "max_num_batched_tokens": 8192,
                "enable_chunked_prefill": True,
                "enforce_eager": False,
            }

        # Max batch estimate
        recommendations["max_batch_size"] = self.estimate_max_batch_size(
            model_params_b, sequence_length=2048
        )

        return recommendations


def generate_serving_config(
    model: str,
    gpu_model: str = "MI300X",
    num_gpus: int = 1,
    framework: str = "vllm",
    max_model_len: int = 4096,
) -> Union[VLLMConfig, SGLangConfig]:
    """Convenience function to generate serving configuration."""
    optimizer = ServingOptimizer(gpu_model=gpu_model, num_gpus=num_gpus)
    if framework == "vllm":
        return optimizer.generate_vllm_config(model=model, max_model_len=max_model_len)
    elif framework == "sglang":
        return optimizer.generate_sglang_config(model=model, max_model_len=max_model_len)
    else:
        raise ValueError(f"Unknown framework: {framework}. Use 'vllm' or 'sglang'.")
