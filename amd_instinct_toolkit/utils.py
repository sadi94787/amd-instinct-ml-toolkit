"""
Common utilities for AMD Instinct ML Toolkit.
"""

import os
import sys
import json
import logging
import platform
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict

logger = logging.getLogger(__name__)

# Known AMD GPU architectures and their specs
AMD_GPU_ARCHITECTURES: Dict[str, Dict[str, Any]] = {
    "MI300X": {
        "vram_gb": 192,
        "compute_units": 304,
        "memory_bandwidth_tb_s": 5.3,
        "architecture": "CDNA 3",
        "fp16_tflops": 1307.4,
        "bf16_tflops": 1307.4,
        "fp32_tflops": 653.7,
        "tf32_tflops": 653.7,
        "int8_tops": 2614.9,
        "streaming_multiprocessors": 304,
        "l2_cache_mb": 256,
        "interconnect": "Infinity Fabric",
    },
    "MI300A": {
        "vram_gb": 128,
        "compute_units": 228,
        "memory_bandwidth_tb_s": 5.3,
        "architecture": "CDNA 3",
        "fp16_tflops": 817.4,
        "bf16_tflops": 817.4,
        "fp32_tflops": 408.7,
        "tf32_tflops": 408.7,
        "int8_tops": 1634.9,
        "streaming_multiprocessors": 228,
        "l2_cache_mb": 256,
        "interconnect": "Infinity Fabric",
    },
    "MI250X": {
        "vram_gb": 128,
        "compute_units": 220,
        "memory_bandwidth_tb_s": 3.2,
        "architecture": "CDNA 2",
        "fp16_tflops": 383.0,
        "bf16_tflops": 383.0,
        "fp32_tflops": 47.9,
        "tf32_tflops": 47.9,
        "int8_tops": 766.0,
        "streaming_multiprocessors": 220,
        "l2_cache_mb": 16,
        "interconnect": "Infinity Fabric",
    },
    "MI250": {
        "vram_gb": 128,
        "compute_units": 208,
        "memory_bandwidth_tb_s": 3.2,
        "architecture": "CDNA 2",
        "fp16_tflops": 362.1,
        "bf16_tflops": 362.1,
        "fp32_tflops": 45.3,
        "tf32_tflops": 45.3,
        "int8_tops": 724.2,
        "streaming_multiprocessors": 208,
        "l2_cache_mb": 16,
        "interconnect": "Infinity Fabric",
    },
    "MI210": {
        "vram_gb": 64,
        "compute_units": 104,
        "memory_bandwidth_tb_s": 1.6,
        "architecture": "CDNA 2",
        "fp16_tflops": 181.0,
        "bf16_tflops": 181.0,
        "fp32_tflops": 22.6,
        "tf32_tflops": 22.6,
        "int8_tops": 362.1,
        "streaming_multiprocessors": 104,
        "l2_cache_mb": 8,
        "interconnect": "Infinity Fabric",
    },
    "MI100": {
        "vram_gb": 32,
        "compute_units": 120,
        "memory_bandwidth_tb_s": 1.23,
        "architecture": "CDNA 1",
        "fp16_tflops": 184.6,
        "bf16_tflops": 92.3,
        "fp32_tflops": 23.1,
        "tf32_tflops": 23.1,
        "int8_tops": 368.6,
        "streaming_multiprocessors": 120,
        "l2_cache_mb": 8,
        "interconnect": "Infinity Fabric",
    },
    "RX7900XTX": {
        "vram_gb": 24,
        "compute_units": 96,
        "memory_bandwidth_tb_s": 0.96,
        "architecture": "RDNA 3",
        "fp16_tflops": 122.8,
        "bf16_tflops": 61.4,
        "fp32_tflops": 61.4,
        "tf32_tflops": 61.4,
        "int8_tops": 245.6,
        "streaming_multiprocessors": 96,
        "l2_cache_mb": 6,
        "interconnect": "PCIe 4.0",
    },
}

# Recommended environment variables for AMD ROCm + PyTorch
RECOMMENDED_ENV_VARS: Dict[str, str] = {
    # ROCm/HIP settings
    "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
    "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
    "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "CUDA_VISIBLE_DEVICES": "",  # Disable CUDA detection
    # Performance tuning
    "GPU_MAX_HW_QUEUES": "8",
    "HSA_ENABLE_SDMA": "0",
    "TORCH_BLAS_PREFER_HIPBLASLT": "1",
    # Memory management
    "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512",
    "MALLOC_TRIM_THRESHOLD_": "131072",
    # Debugging (disable in production)
    "HIP_FORCE_DEV_KERNARG": "1",
    "AMD_LOG_LEVEL": "3",
    # NCCL settings for multi-GPU
    "NCCL_SOCKET_IFNAME": "eth0",
    "NCCL_IB_DISABLE": "0",
    "NCCL_P2P_LEVEL": "NVL",
}


def run_command(
    cmd: Union[str, List[str]],
    timeout: int = 30,
    check: bool = False,
    capture_output: bool = True,
) -> Tuple[int, str, str]:
    """Run a shell command and return (returncode, stdout, stderr)."""
    try:
        if isinstance(cmd, str):
            cmd_list = cmd.split()
        else:
            cmd_list = cmd
        result = subprocess.run(
            cmd_list,
            capture_output=capture_output,
            text=True,
            timeout=timeout,
            check=check,
        )
        return result.returncode, result.stdout.strip(), result.stderr.strip()
    except FileNotFoundError:
        return -1, "", f"Command not found: {cmd_list[0]}"
    except subprocess.TimeoutExpired:
        return -2, "", f"Command timed out after {timeout}s"
    except Exception as e:
        return -3, "", str(e)


def get_rocm_path() -> Optional[Path]:
    """Find ROCm installation path."""
    candidates = [
        Path("/opt/rocm"),
        Path("/opt/rocm-6.0"),
        Path("/opt/rocm-5.7"),
        Path("/opt/rocm-6.1"),
        Path("/opt/rocm-6.2"),
        Path("/opt/rocm-6.3"),
        Path.home() / ".local" / "rocm",
    ]
    # Check environment variable first
    env_path = os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    # Check candidates
    for p in candidates:
        if p.exists():
            return p

    return None


def format_bytes(size_bytes: int) -> str:
    """Format bytes to human-readable string."""
    if size_bytes < 0:
        return "N/A"
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(size_bytes) < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def format_duration(seconds: float) -> str:
    """Format seconds to human-readable duration."""
    if seconds < 0:
        return "N/A"
    if seconds < 1:
        return f"{seconds*1000:.2f}ms"
    if seconds < 60:
        return f"{seconds:.2f}s"
    if seconds < 3600:
        m, s = divmod(seconds, 60)
        return f"{int(m)}m {s:.1f}s"
    h, remainder = divmod(seconds, 3600)
    m, s = divmod(remainder, 60)
    return f"{int(h)}h {int(m)}m {s:.0f}s"


def get_system_info() -> Dict[str, Any]:
    """Collect basic system information."""
    info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "python_impl": platform.python_implementation(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "hostname": platform.node(),
        "os": platform.system(),
    }

    # Try to get memory info
    try:
        with open("/proc/meminfo") as f:
            meminfo = f.read()
        for line in meminfo.split("\n"):
            if line.startswith("MemTotal:"):
                mem_kb = int(line.split()[1])
                info["total_ram_gb"] = round(mem_kb / (1024 * 1024), 1)
                break
    except (FileNotFoundError, ValueError):
        pass

    return info


def save_json(data: Any, path: Union[str, Path], indent: int = 2) -> None:
    """Save data to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=indent, default=str)
    logger.info(f"Saved JSON to {path}")


def load_json(path: Union[str, Path]) -> Any:
    """Load data from JSON file."""
    path = Path(path)
    with open(path) as f:
        return json.load(f)


def check_torch_rocm() -> Tuple[bool, Optional[str]]:
    """Check if PyTorch is built with ROCm support."""
    try:
        import torch

        version = torch.__version__
        if hasattr(torch.version, "hip") and torch.version.hip:
            return True, torch.version.hip
        if "rocm" in version.lower() or "+rocm" in version:
            return True, version
        return False, None
    except ImportError:
        return False, None


def get_available_gpus() -> List[int]:
    """Get list of available GPU indices."""
    try:
        import torch

        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except ImportError:
        pass

    # Fallback: try rocm-smi
    rc, stdout, _ = run_command(["rocm-smi", "--showid"])
    if rc == 0:
        gpu_ids = []
        for line in stdout.split("\n"):
            line = line.strip()
            if line and line[0].isdigit():
                parts = line.split()
                if parts:
                    try:
                        gpu_ids.append(int(parts[0]))
                    except ValueError:
                        pass
        return gpu_ids

    return []


class ColoredOutput:
    """ANSI color codes for terminal output."""

    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    UNDERLINE = "\033[4m"
    END = "\033[0m"

    @classmethod
    def disable(cls) -> None:
        """Disable colored output."""
        cls.HEADER = ""
        cls.BLUE = ""
        cls.CYAN = ""
        cls.GREEN = ""
        cls.YELLOW = ""
        cls.RED = ""
        cls.BOLD = ""
        cls.UNDERLINE = ""
        cls.END = ""


def setup_logging(level: str = "INFO", colored: bool = True) -> None:
    """Setup logging configuration."""
    if not colored:
        ColoredOutput.disable()

    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
