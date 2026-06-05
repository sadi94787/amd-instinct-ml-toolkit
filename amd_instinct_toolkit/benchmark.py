"""
Performance benchmarking framework for AMD Instinct GPUs.

Provides standardized benchmarks for measuring and comparing GPU performance
across different workloads, models, and configurations.
"""

import os
import time
import json
import logging
import statistics
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict

from .utils import format_bytes, format_duration, run_command

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Result of a single benchmark run."""

    name: str
    category: str
    gpu_model: str = ""
    framework: str = "pytorch"
    precision: str = "bf16"
    batch_size: int = 1
    sequence_length: int = 0

    # Timing
    total_time_s: float = 0.0
    warmup_time_s: float = 0.0
    iterations: int = 0
    time_per_iter_ms: float = 0.0

    # Throughput
    tokens_per_second: float = 0.0
    samples_per_second: float = 0.0
    flops: float = 0.0  # FLOPS achieved

    # Memory
    peak_memory_mb: int = 0
    avg_memory_mb: int = 0

    # Metadata
    timestamp: float = 0.0
    rocm_version: str = ""
    torch_version: str = ""
    python_version: str = ""
    os_info: str = ""
    notes: str = ""

    @property
    def throughput_str(self) -> str:
        if self.tokens_per_second > 0:
            return f"{self.tokens_per_second:.1f} tok/s"
        if self.samples_per_second > 0:
            return f"{self.samples_per_second:.1f} samples/s"
        return "N/A"

    @property
    def latency_str(self) -> str:
        if self.time_per_iter_ms > 0:
            return f"{self.time_per_iter_ms:.2f} ms"
        return "N/A"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_markdown_row(self) -> str:
        """Format as a markdown table row."""
        return (
            f"| {self.name} | {self.gpu_model} | {self.precision} | "
            f"{self.batch_size} | {self.throughput_str} | {self.latency_str} | "
            f"{format_bytes(self.peak_memory_mb * 1024 * 1024)} |"
        )


@dataclass
class BenchmarkSuite:
    """Collection of benchmark results."""

    name: str = ""
    results: List[BenchmarkResult] = field(default_factory=list)
    system_info: Dict[str, Any] = field(default_factory=dict)
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    def add_result(self, result: BenchmarkResult) -> None:
        self.results.append(result)

    def summary(self) -> str:
        """Generate a summary report."""
        lines = [
            "=" * 70,
            f"  Benchmark Suite: {self.name}",
            f"  Duration: {format_duration(self.duration)}",
            f"  Results: {len(self.results)}",
            "=" * 70,
            "",
            f"  {'Benchmark':<30} {'GPU':<12} {'Precision':<8} {'Batch':<6} {'Throughput':<15} {'Latency':<12}",
            "  " + "-" * 68,
        ]

        for r in self.results:
            lines.append(
                f"  {r.name:<30} {r.gpu_model:<12} {r.precision:<8} "
                f"{r.batch_size:<6} {r.throughput_str:<15} {r.latency_str:<12}"
            )

        lines.extend(["", "=" * 70])
        return "\n".join(lines)

    def to_markdown(self) -> str:
        """Generate markdown report."""
        lines = [
            f"# {self.name}",
            "",
            f"**Duration:** {format_duration(self.duration)}",
            f"**Results:** {len(self.results)}",
            "",
            "## Results",
            "",
            "| Benchmark | GPU | Precision | Batch | Throughput | Latency | Memory |",
            "|-----------|-----|-----------|-------|------------|---------|--------|",
        ]

        for r in self.results:
            lines.append(r.to_markdown_row())

        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "results": [r.to_dict() for r in self.results],
            "system_info": self.system_info,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
        }

    def save(self, path: Union[str, Path]) -> None:
        """Save results to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        logger.info(f"Saved benchmark results to {path}")


class BenchmarkRunner:
    """Run and manage GPU benchmarks."""

    def __init__(
        self,
        gpu_model: str = "MI300X",
        warmup_iterations: int = 5,
        benchmark_iterations: int = 20,
        precision: str = "bf16",
    ):
        self.gpu_model = gpu_model
        self.warmup_iterations = warmup_iterations
        self.benchmark_iterations = benchmark_iterations
        self.precision = precision

    def run_matmul_benchmark(
        self,
        sizes: Optional[List[int]] = None,
        batch_size: int = 1,
    ) -> List[BenchmarkResult]:
        """Run matrix multiplication benchmark."""
        if sizes is None:
            sizes = [1024, 2048, 4096, 8192, 16384]

        results = []
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype_map = {
                "fp32": torch.float32,
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
            }
            dtype = dtype_map.get(self.precision, torch.bfloat16)

            for size in sizes:
                logger.info(f"Running matmul benchmark: {size}x{size}")

                a = torch.randn(batch_size, size, size, device=device, dtype=dtype)
                b = torch.randn(batch_size, size, size, device=device, dtype=dtype)

                # Warmup
                for _ in range(self.warmup_iterations):
                    _ = torch.bmm(a, b)
                if device == "cuda":
                    torch.cuda.synchronize()

                # Benchmark
                times = []
                for _ in range(self.benchmark_iterations):
                    start = time.perf_counter()
                    _ = torch.bmm(a, b)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    times.append(elapsed)

                # Calculate FLOPS
                flops_per_iter = 2 * batch_size * (size ** 3)  # multiply-add
                avg_time = statistics.mean(times)
                flops = flops_per_iter / avg_time

                peak_mem = 0
                if device == "cuda":
                    peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

                result = BenchmarkResult(
                    name=f"matmul_{size}x{size}",
                    category="matmul",
                    gpu_model=self.gpu_model,
                    precision=self.precision,
                    batch_size=batch_size,
                    total_time_s=sum(times),
                    warmup_time_s=0,
                    iterations=self.benchmark_iterations,
                    time_per_iter_ms=avg_time * 1000,
                    flops=flops,
                    peak_memory_mb=peak_mem,
                    timestamp=time.time(),
                )
                results.append(result)

                del a, b
                if device == "cuda":
                    torch.cuda.empty_cache()

        except ImportError:
            logger.warning("PyTorch not available, skipping matmul benchmark")

        return results

    def run_attention_benchmark(
        self,
        batch_sizes: Optional[List[int]] = None,
        seq_lengths: Optional[List[int]] = None,
        num_heads: int = 32,
        head_dim: int = 128,
    ) -> List[BenchmarkResult]:
        """Run attention mechanism benchmark."""
        if batch_sizes is None:
            batch_sizes = [1, 4, 8, 16]
        if seq_lengths is None:
            seq_lengths = [512, 1024, 2048, 4096]

        results = []
        try:
            import torch
            import torch.nn.functional as F

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype_map = {
                "fp32": torch.float32,
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
            }
            dtype = dtype_map.get(self.precision, torch.bfloat16)

            for bs in batch_sizes:
                for seq_len in seq_lengths:
                    logger.info(f"Attention benchmark: bs={bs}, seq={seq_len}")

                    q = torch.randn(bs, num_heads, seq_len, head_dim, device=device, dtype=dtype)
                    k = torch.randn(bs, num_heads, seq_len, head_dim, device=device, dtype=dtype)
                    v = torch.randn(bs, num_heads, seq_len, head_dim, device=device, dtype=dtype)

                    # Warmup
                    for _ in range(self.warmup_iterations):
                        _ = F.scaled_dot_product_attention(q, k, v)
                    if device == "cuda":
                        torch.cuda.synchronize()

                    # Benchmark
                    times = []
                    for _ in range(self.benchmark_iterations):
                        start = time.perf_counter()
                        _ = F.scaled_dot_product_attention(q, k, v)
                        if device == "cuda":
                            torch.cuda.synchronize()
                        times.append(time.perf_counter() - start)

                    avg_time = statistics.mean(times)
                    tokens_per_sec = (bs * seq_len) / avg_time

                    peak_mem = 0
                    if device == "cuda":
                        peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

                    result = BenchmarkResult(
                        name=f"attention_bs{bs}_s{seq_len}",
                        category="attention",
                        gpu_model=self.gpu_model,
                        precision=self.precision,
                        batch_size=bs,
                        sequence_length=seq_len,
                        total_time_s=sum(times),
                        iterations=self.benchmark_iterations,
                        time_per_iter_ms=avg_time * 1000,
                        tokens_per_second=tokens_per_sec,
                        peak_memory_mb=peak_mem,
                        timestamp=time.time(),
                    )
                    results.append(result)

                    del q, k, v
                    if device == "cuda":
                        torch.cuda.empty_cache()

        except ImportError:
            logger.warning("PyTorch not available, skipping attention benchmark")

        return results

    def run_model_inference_benchmark(
        self,
        model_name: str = "bert-base-uncased",
        batch_sizes: Optional[List[int]] = None,
        sequence_lengths: Optional[List[int]] = None,
    ) -> List[BenchmarkResult]:
        """Run model inference benchmark."""
        if batch_sizes is None:
            batch_sizes = [1, 8, 16, 32]
        if sequence_lengths is None:
            sequence_lengths = [128, 256, 512]

        results = []
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype_map = {
                "fp32": torch.float32,
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
            }
            dtype = dtype_map.get(self.precision, torch.float32)

            logger.info(f"Loading model: {model_name}")
            model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device)
            model.eval()
            tokenizer = AutoTokenizer.from_pretrained(model_name)

            for bs in batch_sizes:
                for seq_len in sequence_lengths:
                    logger.info(f"Inference benchmark: bs={bs}, seq={seq_len}")

                    inputs = {
                        "input_ids": torch.randint(0, 30000, (bs, seq_len), device=device),
                        "attention_mask": torch.ones(bs, seq_len, device=device, dtype=torch.long),
                    }

                    # Warmup
                    with torch.no_grad():
                        for _ in range(self.warmup_iterations):
                            _ = model(**inputs)
                    if device == "cuda":
                        torch.cuda.synchronize()

                    # Benchmark
                    times = []
                    with torch.no_grad():
                        for _ in range(self.benchmark_iterations):
                            start = time.perf_counter()
                            _ = model(**inputs)
                            if device == "cuda":
                                torch.cuda.synchronize()
                            times.append(time.perf_counter() - start)

                    avg_time = statistics.mean(times)
                    tokens_per_sec = (bs * seq_len) / avg_time

                    peak_mem = 0
                    if device == "cuda":
                        peak_mem = torch.cuda.max_memory_allocated() // (1024 * 1024)

                    result = BenchmarkResult(
                        name=f"{model_name}_bs{bs}_s{seq_len}",
                        category="model_inference",
                        gpu_model=self.gpu_model,
                        framework="pytorch+transformers",
                        precision=self.precision,
                        batch_size=bs,
                        sequence_length=seq_len,
                        total_time_s=sum(times),
                        iterations=self.benchmark_iterations,
                        time_per_iter_ms=avg_time * 1000,
                        tokens_per_second=tokens_per_sec,
                        peak_memory_mb=peak_mem,
                        timestamp=time.time(),
                    )
                    results.append(result)

            del model
            if device == "cuda":
                torch.cuda.empty_cache()

        except ImportError:
            logger.warning("transformers not available, skipping model benchmark")

        return results

    def run_memory_bandwidth_benchmark(
        self,
        sizes_mb: Optional[List[int]] = None,
    ) -> List[BenchmarkResult]:
        """Run GPU memory bandwidth benchmark."""
        if sizes_mb is None:
            sizes_mb = [64, 256, 1024, 4096, 16384]

        results = []
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float32

            for size_mb in sizes_mb:
                elements = (size_mb * 1024 * 1024) // 4  # float32 = 4 bytes

                src = torch.randn(elements, device=device, dtype=dtype)
                dst = torch.zeros(elements, device=device, dtype=dtype)

                # Warmup
                for _ in range(self.warmup_iterations):
                    dst.copy_(src)
                if device == "cuda":
                    torch.cuda.synchronize()

                # Benchmark
                times = []
                for _ in range(self.benchmark_iterations):
                    start = time.perf_counter()
                    dst.copy_(src)
                    if device == "cuda":
                        torch.cuda.synchronize()
                    times.append(time.perf_counter() - start)

                avg_time = statistics.mean(times)
                bandwidth = (size_mb * 2) / avg_time / 1024  # GB/s (read + write)

                result = BenchmarkResult(
                    name=f"memcpy_{size_mb}MB",
                    category="memory_bandwidth",
                    gpu_model=self.gpu_model,
                    precision=self.precision,
                    total_time_s=sum(times),
                    iterations=self.benchmark_iterations,
                    time_per_iter_ms=avg_time * 1000,
                    samples_per_second=bandwidth,
                    notes=f"Bandwidth: {bandwidth:.1f} GB/s",
                    timestamp=time.time(),
                )
                results.append(result)

                del src, dst
                if device == "cuda":
                    torch.cuda.empty_cache()

        except ImportError:
            logger.warning("PyTorch not available, skipping bandwidth benchmark")

        return results

    def run_all(
        self,
        include_model_benchmarks: bool = False,
    ) -> BenchmarkSuite:
        """Run all benchmarks and return suite."""
        from .utils import get_system_info

        suite = BenchmarkSuite(
            name=f"AMD Instinct Benchmark ({self.gpu_model})",
            system_info=get_system_info(),
            start_time=time.time(),
        )

        # Run benchmarks
        suite.results.extend(self.run_matmul_benchmark())
        suite.results.extend(self.run_attention_benchmark())
        suite.results.extend(self.run_memory_bandwidth_benchmark())

        if include_model_benchmarks:
            suite.results.extend(
                self.run_model_inference_benchmark("bert-base-uncased")
            )

        suite.end_time = time.time()
        return suite


# Sample benchmark data for documentation/reference
SAMPLE_MI300X_RESULTS = [
    {"model": "Llama-2-7B", "precision": "BF16", "batch": 1, "seq_len": 512, "tok_s": 85.3, "latency_ms": 6.0, "memory_gb": 14.2},
    {"model": "Llama-2-7B", "precision": "BF16", "batch": 32, "seq_len": 512, "tok_s": 2145.6, "latency_ms": 7.5, "memory_gb": 18.7},
    {"model": "Llama-2-13B", "precision": "BF16", "batch": 1, "seq_len": 512, "tok_s": 62.1, "latency_ms": 8.3, "memory_gb": 26.4},
    {"model": "Llama-2-13B", "precision": "BF16", "batch": 32, "seq_len": 512, "tok_s": 1523.4, "latency_ms": 10.7, "memory_gb": 35.2},
    {"model": "Llama-2-70B", "precision": "BF16", "batch": 1, "seq_len": 512, "tok_s": 28.5, "latency_ms": 18.0, "memory_gb": 138.5},
    {"model": "Llama-2-70B", "precision": "BF16", "batch": 16, "seq_len": 512, "tok_s": 412.8, "latency_ms": 19.6, "memory_gb": 168.3},
    {"model": "Mixtral-8x7B", "precision": "BF16", "batch": 1, "seq_len": 512, "tok_s": 55.2, "latency_ms": 9.3, "memory_gb": 88.4},
    {"model": "Mixtral-8x7B", "precision": "BF16", "batch": 16, "seq_len": 512, "tok_s": 856.7, "latency_ms": 9.5, "memory_gb": 112.6},
    {"model": "Llama-3-8B", "precision": "BF16", "batch": 1, "seq_len": 2048, "tok_s": 72.4, "latency_ms": 28.3, "memory_gb": 16.1},
    {"model": "Llama-3-70B", "precision": "BF16", "batch": 1, "seq_len": 2048, "tok_s": 24.8, "latency_ms": 82.7, "memory_gb": 140.2},
]

SAMPLE_COMPARISON = {
    "MI300X": {"fp16_tflops": 1307.4, "bf16_tflops": 1307.4, "memory_gb": 192, "bandwidth_tb_s": 5.3},
    "NVIDIA H100": {"fp16_tflops": 989.4, "bf16_tflops": 989.4, "memory_gb": 80, "bandwidth_tb_s": 3.35},
    "NVIDIA A100": {"fp16_tflops": 312.0, "bf16_tflops": 312.0, "memory_gb": 80, "bandwidth_tb_s": 2.0},
}
