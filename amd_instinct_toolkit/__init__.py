"""
AMD Instinct ML Toolkit
=======================

A Python toolkit for optimizing ML workloads on AMD Instinct GPUs (MI300X).

Features:
    - ROCm environment detection and health checks
    - Optimal PyTorch configuration for AMD GPUs
    - Memory profiling for MI300X (192GB VRAM)
    - Performance benchmarking framework
    - Model serving optimization (vLLM, SGLang)
    - Multi-GPU training configuration

Usage:
    >>> from amd_instinct_toolkit import ROCmDetector, ConfigGenerator
    >>> detector = ROCmDetector()
    >>> info = detector.detect()
    >>> print(info)
"""

__version__ = "0.1.0"
__author__ = "Didi Asputra"
__email__ = "bendidiasputra@gmail.com"
__license__ = "MIT"
__url__ = "https://github.com/bendidiasputra/amd-instinct-ml-toolkit"

from .rocm_detect import ROCmDetector, GPUInfo, ROCmInfo
from .config_gen import ConfigGenerator, PyTorchConfig, ROCmConfig
from .memory_profiler import MemoryProfiler, MemorySnapshot
from .benchmark import BenchmarkRunner, BenchmarkResult
from .serving import ServingOptimizer, VLLMConfig, SGLangConfig
from .multi_gpu import MultiGPUConfigurator, TrainingConfig

__all__ = [
    # ROCm Detection
    "ROCmDetector",
    "GPUInfo",
    "ROCmInfo",
    # Configuration
    "ConfigGenerator",
    "PyTorchConfig",
    "ROCmConfig",
    # Memory
    "MemoryProfiler",
    "MemorySnapshot",
    # Benchmarking
    "BenchmarkRunner",
    "BenchmarkResult",
    # Serving
    "ServingOptimizer",
    "VLLMConfig",
    "SGLangConfig",
    # Multi-GPU
    "MultiGPUConfigurator",
    "TrainingConfig",
]
