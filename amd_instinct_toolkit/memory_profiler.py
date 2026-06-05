"""
GPU memory profiling and optimization utilities for AMD Instinct GPUs.

Provides tools to monitor, profile, and optimize GPU memory usage,
particularly useful for the 192GB VRAM of MI300X.
"""

import os
import time
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from contextlib import contextmanager

from .utils import format_bytes, run_command

logger = logging.getLogger(__name__)


@dataclass
class MemorySnapshot:
    """Snapshot of GPU memory state."""

    timestamp: float = 0.0
    gpu_index: int = 0
    total_mb: int = 0
    used_mb: int = 0
    free_mb: int = 0
    cached_mb: int = 0
    allocated_mb: int = 0
    reserved_mb: int = 0
    max_allocated_mb: int = 0
    fragmentation_pct: float = 0.0
    temperature_c: float = 0.0

    @property
    def usage_pct(self) -> float:
        if self.total_mb == 0:
            return 0.0
        return round((self.used_mb / self.total_mb) * 100, 2)

    @property
    def total_gb(self) -> float:
        return round(self.total_mb / 1024, 2)

    @property
    def used_gb(self) -> float:
        return round(self.used_mb / 1024, 2)

    @property
    def free_gb(self) -> float:
        return round(self.free_mb / 1024, 2)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryProfile:
    """Complete memory profile with multiple snapshots."""

    snapshots: List[MemorySnapshot] = field(default_factory=list)
    peak_used_mb: int = 0
    peak_reserved_mb: int = 0
    avg_used_mb: float = 0.0
    model_params_gb: float = 0.0
    optimizer_state_gb: float = 0.0
    activations_gb: float = 0.0
    gradient_gb: float = 0.0
    overhead_gb: float = 0.0

    @property
    def peak_used_gb(self) -> float:
        return round(self.peak_used_mb / 1024, 2)

    @property
    def duration(self) -> float:
        if len(self.snapshots) < 2:
            return 0.0
        return self.snapshots[-1].timestamp - self.snapshots[0].timestamp

    def summary(self) -> str:
        """Return human-readable summary."""
        lines = [
            "=" * 50,
            "  Memory Profile Summary",
            "=" * 50,
            f"  Snapshots:       {len(self.snapshots)}",
            f"  Duration:        {self.duration:.2f}s",
            f"  Peak Used:       {self.peak_used_gb:.2f} GB",
            f"  Avg Used:        {round(self.avg_used_mb / 1024, 2):.2f} GB",
        ]
        if self.model_params_gb > 0:
            lines.extend([
                "",
                "  Memory Breakdown:",
                f"    Model Params:  {self.model_params_gb:.2f} GB",
                f"    Optimizer:     {self.optimizer_state_gb:.2f} GB",
                f"    Activations:   {self.activations_gb:.2f} GB",
                f"    Gradients:     {self.gradient_gb:.2f} GB",
                f"    Overhead:      {self.overhead_gb:.2f} GB",
            ])
        lines.append("=" * 50)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshots": [s.to_dict() for s in self.snapshots],
            "peak_used_mb": self.peak_used_mb,
            "peak_reserved_mb": self.peak_reserved_mb,
            "avg_used_mb": self.avg_used_mb,
            "model_params_gb": self.model_params_gb,
            "optimizer_state_gb": self.optimizer_state_gb,
            "activations_gb": self.activations_gb,
            "gradient_gb": self.gradient_gb,
            "overhead_gb": self.overhead_gb,
        }


class MemoryProfiler:
    """Profile and monitor GPU memory usage on AMD Instinct GPUs."""

    def __init__(
        self,
        gpu_index: int = 0,
        poll_interval: float = 0.1,
        track_pytorch: bool = True,
    ):
        self.gpu_index = gpu_index
        self.poll_interval = poll_interval
        self.track_pytorch = track_pytorch
        self._snapshots: List[MemorySnapshot] = []
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._peak_allocated = 0
        self._peak_reserved = 0

    def get_current_snapshot(self) -> MemorySnapshot:
        """Take a snapshot of current GPU memory state."""
        snapshot = MemorySnapshot(
            timestamp=time.time(),
            gpu_index=self.gpu_index,
        )

        # Try PyTorch first
        try:
            import torch

            if torch.cuda.is_available():
                snapshot.total_mb = torch.cuda.get_device_properties(
                    self.gpu_index
                ).total_mem // (1024 * 1024)
                snapshot.allocated_mb = torch.cuda.memory_allocated(
                    self.gpu_index
                ) // (1024 * 1024)
                snapshot.reserved_mb = torch.cuda.memory_reserved(
                    self.gpu_index
                ) // (1024 * 1024)
                snapshot.max_allocated_mb = torch.cuda.max_memory_allocated(
                    self.gpu_index
                ) // (1024 * 1024)
                snapshot.used_mb = snapshot.allocated_mb
                snapshot.free_mb = snapshot.total_mb - snapshot.used_mb

                # Update peaks
                self._peak_allocated = max(self._peak_allocated, snapshot.allocated_mb)
                self._peak_reserved = max(self._peak_reserved, snapshot.reserved_mb)

                return snapshot
        except (ImportError, RuntimeError):
            pass

        # Fallback: rocm-smi
        rc, stdout, _ = run_command(
            ["rocm-smi", "-d", str(self.gpu_index), "--showmeminfo", "vram", "--json"]
        )
        if rc == 0:
            try:
                data = json.loads(stdout)
                key = f"card{self.gpu_index}"
                if key in data:
                    card = data[key]
                    total = int(card.get("VRAM Total Memory (B)", 0))
                    used = int(card.get("VRAM Total Used Memory (B)", 0))
                    snapshot.total_mb = total // (1024 * 1024)
                    snapshot.used_mb = used // (1024 * 1024)
                    snapshot.free_mb = snapshot.total_mb - snapshot.used_mb
            except (json.JSONDecodeError, KeyError, ValueError):
                pass

        # Get temperature
        rc, stdout, _ = run_command(
            ["rocm-smi", "-d", str(self.gpu_index), "-t", "--json"]
        )
        if rc == 0:
            try:
                data = json.loads(stdout)
                key = f"card{self.gpu_index}"
                if key in data:
                    temp = data[key].get("Temperature (Sensor edge) (C)", 0)
                    snapshot.temperature_c = float(temp)
            except (json.JSONDecodeError, KeyError, ValueError):
                pass

        return snapshot

    def start_monitoring(self) -> None:
        """Start background memory monitoring."""
        if self._monitoring:
            return

        self._monitoring = True
        self._snapshots = []

        def _monitor():
            while self._monitoring:
                snapshot = self.get_current_snapshot()
                self._snapshots.append(snapshot)
                time.sleep(self.poll_interval)

        self._monitor_thread = threading.Thread(target=_monitor, daemon=True)
        self._monitor_thread.start()
        logger.info(f"Started memory monitoring (interval={self.poll_interval}s)")

    def stop_monitoring(self) -> List[MemorySnapshot]:
        """Stop monitoring and return collected snapshots."""
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
            self._monitor_thread = None
        logger.info(f"Stopped monitoring. {len(self._snapshots)} snapshots collected.")
        return self._snapshots

    def get_profile(self) -> MemoryProfile:
        """Generate a memory profile from collected snapshots."""
        profile = MemoryProfile(snapshots=list(self._snapshots))

        if self._snapshots:
            used_values = [s.used_mb for s in self._snapshots if s.used_mb > 0]
            if used_values:
                profile.peak_used_mb = max(used_values)
                profile.avg_used_mb = sum(used_values) / len(used_values)

            reserved_values = [s.reserved_mb for s in self._snapshots if s.reserved_mb > 0]
            if reserved_values:
                profile.peak_reserved_mb = max(reserved_values)

        return profile

    @contextmanager
    def profile(self, label: str = ""):
        """Context manager for profiling a code block."""
        logger.info(f"Starting memory profile{' - ' + label if label else ''}")
        self.start_monitoring()
        yield self
        self.stop_monitoring()
        profile = self.get_profile()
        logger.info(f"Peak memory: {profile.peak_used_gb:.2f} GB")
        return profile

    def estimate_model_memory(
        self,
        num_params: int,
        precision: str = "bf16",
        batch_size: int = 1,
        sequence_length: int = 2048,
        optimizer: str = "adamw",
        training: bool = True,
    ) -> Dict[str, float]:
        """Estimate memory requirements for a model.

        Args:
            num_params: Number of model parameters
            precision: Model precision (fp32, fp16, bf16)
            batch_size: Batch size
            sequence_length: Sequence length for transformer models
            optimizer: Optimizer type (adamw, sgd, etc.)
            training: Whether to estimate for training or inference

        Returns:
            Dictionary with memory estimates in GB
        """
        # Bytes per parameter based on precision
        bytes_per_param = {
            "fp32": 4,
            "fp16": 2,
            "bf16": 2,
            "int8": 1,
            "int4": 0.5,
        }
        bpp = bytes_per_param.get(precision, 2)

        # Model parameters memory
        params_gb = (num_params * bpp) / (1024 ** 3)

        result = {
            "model_params_gb": params_gb,
            "total_gb": params_gb,
        }

        if training:
            # Optimizer states (AdamW: 2x model size for fp32 states)
            if optimizer == "adamw":
                optimizer_gb = params_gb * 2  # m and v states
            elif optimizer == "sgd":
                optimizer_gb = params_gb * 0.5
            else:
                optimizer_gb = params_gb * 2

            # Gradients
            gradients_gb = params_gb

            # Activations (rough estimate)
            # For transformers: ~batch_size * seq_len * hidden_dim * num_layers * bytes
            activations_gb = (batch_size * sequence_length * 8192 * 32 * 4) / (1024 ** 3)

            result["optimizer_state_gb"] = optimizer_gb
            result["gradient_gb"] = gradients_gb
            result["activations_gb"] = activations_gb
            result["total_gb"] = params_gb + optimizer_gb + gradients_gb + activations_gb

            # With gradient checkpointing, activations can be reduced
            result["with_checkpointing_gb"] = (
                params_gb + optimizer_gb + gradients_gb + activations_gb * 0.3
            )
        else:
            # Inference: KV cache estimate
            # ~2 * batch_size * num_layers * seq_len * hidden_dim * bytes
            kv_cache_gb = (2 * batch_size * 32 * sequence_length * 8192 * bpp) / (1024 ** 3)
            result["kv_cache_gb"] = kv_cache_gb
            result["total_gb"] = params_gb + kv_cache_gb

        # Add ~10% overhead
        result["overhead_gb"] = result["total_gb"] * 0.1
        result["total_with_overhead_gb"] = result["total_gb"] + result["overhead_gb"]

        return result

    def can_fit_model(
        self,
        num_params: int,
        precision: str = "bf16",
        batch_size: int = 1,
        training: bool = True,
        safety_margin: float = 0.9,
    ) -> Tuple[bool, Dict[str, float]]:
        """Check if a model fits in GPU memory.

        Returns:
            Tuple of (fits, memory_estimates)
        """
        snapshot = self.get_current_snapshot()
        available_mb = snapshot.total_mb - snapshot.used_mb
        available_gb = available_mb / 1024 * safety_margin

        estimates = self.estimate_model_memory(
            num_params=num_params,
            precision=precision,
            batch_size=batch_size,
            training=training,
        )

        fits = estimates["total_with_overhead_gb"] <= available_gb
        return fits, estimates

    def reset_peak_stats(self) -> None:
        """Reset peak memory statistics."""
        try:
            import torch
            torch.cuda.reset_peak_memory_stats(self.gpu_index)
        except (ImportError, RuntimeError):
            pass
        self._peak_allocated = 0
        self._peak_reserved = 0

    def save_profile(self, path: Union[str, Path]) -> None:
        """Save memory profile to file."""
        profile = self.get_profile()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(profile.to_dict(), f, indent=2)
        logger.info(f"Saved memory profile to {path}")


def estimate_model_memory(
    model_name_or_params: Union[str, int],
    precision: str = "bf16",
    batch_size: int = 1,
    sequence_length: int = 2048,
    training: bool = True,
) -> Dict[str, float]:
    """Convenience function to estimate model memory requirements.

    Args:
        model_name_or_params: Model name (e.g., 'llama-70b') or param count
        precision: Model precision
        batch_size: Batch size
        sequence_length: Sequence length
        training: Training or inference mode

    Returns:
        Dictionary with memory estimates in GB
    """
    # Common model sizes
    model_params = {
        "llama-7b": 7_000_000_000,
        "llama-8b": 8_000_000_000,
        "llama-13b": 13_000_000_000,
        "llama-33b": 33_000_000_000,
        "llama-65b": 65_000_000_000,
        "llama-70b": 70_000_000_000,
        "mixtral-8x7b": 47_000_000_000,
        "mixtral-8x22b": 141_000_000_000,
        "falcon-40b": 40_000_000_000,
        "falcon-180b": 180_000_000_000,
        "phi-3": 3_800_000_000,
        "mistral-7b": 7_000_000_000,
        "qwen-72b": 72_000_000_000,
        "deepseek-v2": 236_000_000_000,
        "yi-34b": 34_000_000_000,
        "codellama-34b": 34_000_000_000,
    }

    if isinstance(model_name_or_params, str):
        name = model_name_or_params.lower().replace(" ", "-")
        if name in model_params:
            num_params = model_params[name]
        else:
            raise ValueError(
                f"Unknown model: {model_name_or_params}. "
                f"Known models: {', '.join(sorted(model_params.keys()))}"
            )
    else:
        num_params = model_name_or_params

    profiler = MemoryProfiler()
    return profiler.estimate_model_memory(
        num_params=num_params,
        precision=precision,
        batch_size=batch_size,
        sequence_length=sequence_length,
        training=training,
    )
