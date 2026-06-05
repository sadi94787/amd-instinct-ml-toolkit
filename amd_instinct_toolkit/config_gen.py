"""
Configuration generator for PyTorch and ROCm on AMD Instinct GPUs.

Generates optimal environment variables, launch configurations, and
PyTorch settings for maximum performance on AMD hardware.
"""

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from dataclasses import dataclass, field, asdict
from enum import Enum

from .utils import AMD_GPU_ARCHITECTURES, RECOMMENDED_ENV_VARS, run_command

logger = logging.getLogger(__name__)


class PrecisionType(Enum):
    """Supported precision types."""
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8"
    INT8 = "int8"


class WorkloadType(Enum):
    """Types of ML workloads."""
    TRAINING = "training"
    INFERENCE = "inference"
    FINE_TUNING = "fine_tuning"
    SERVING = "serving"


@dataclass
class PyTorchConfig:
    """PyTorch configuration for AMD GPUs."""

    # Environment variables
    env_vars: Dict[str, str] = field(default_factory=dict)

    # PyTorch settings
    torch_compile_mode: str = "max-autotune"
    torch_compile_backend: str = "inductor"
    use_flash_attention: bool = True
    use_cudnn_benchmark: bool = False  # Not applicable for ROCm
    use_tf32: bool = False
    allow_tf32: bool = True
    matmul_precision: str = "high"
    cudnn_enabled: bool = False  # Use MIOpen instead

    # Memory settings
    max_split_size_mb: int = 512
    expandable_segments: bool = True
    memory_fraction: float = 0.9

    # Compute settings
    num_threads: int = 0  # 0 = auto-detect
    deterministic: bool = False
    benchmark: bool = True

    def apply(self) -> None:
        """Apply this configuration to the current environment."""
        import torch

        # Set environment variables
        for key, value in self.env_vars.items():
            os.environ[key] = value

        # PyTorch settings
        if self.num_threads > 0:
            torch.set_num_threads(self.num_threads)
        torch.backends.cudnn.enabled = self.cudnn_enabled
        torch.backends.cudnn.benchmark = self.use_cudnn_benchmark

        # TF32 settings (for ROCm, this affects precision)
        if hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = self.allow_tf32

        torch.use_deterministic_algorithms(self.deterministic)

        logger.info("PyTorch configuration applied successfully")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def generate_env_export(self) -> str:
        """Generate shell export commands for environment variables."""
        lines = ["#!/bin/bash", "# AMD Instinct ML Toolkit - Environment Configuration", ""]
        for key, value in sorted(self.env_vars.items()):
            lines.append(f'export {key}="{value}"')
        return "\n".join(lines)


@dataclass
class ROCmConfig:
    """ROCm-specific configuration."""

    # HIP settings
    hip_visible_devices: str = ""
    hsa_override_gfx_version: str = "11.0.0"
    hsa_enable_sdma: int = 0
    gpu_max_hw_queues: int = 8

    # Memory settings
    hip_mem_pool: str = "default"
    gpu_max_heap_size: int = 80  # Percentage

    # Performance settings
    use_hip_graphs: bool = True
    use_hipblaslt: bool = True
    hipblaslt_workspace_size: int = 256  # MB

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_env_dict(self) -> Dict[str, str]:
        """Convert to environment variable dictionary."""
        env = {}
        if self.hip_visible_devices:
            env["HIP_VISIBLE_DEVICES"] = self.hip_visible_devices
        env["HSA_OVERRIDE_GFX_VERSION"] = self.hsa_override_gfx_version
        env["HSA_ENABLE_SDMA"] = str(self.hsa_enable_sdma)
        env["GPU_MAX_HW_QUEUES"] = str(self.gpu_max_hw_queues)
        env["GPU_MAX_HEAP_SIZE"] = str(self.gpu_max_heap_size)
        return env


@dataclass
class LaunchConfig:
    """Configuration for torchrun/distributed launch."""

    nproc_per_node: int = 1
    nnodes: int = 1
    node_rank: int = 0
    master_addr: str = "localhost"
    master_port: int = 29500
    backend: str = "nccl"
    use_env: bool = True

    def to_torchrun_args(self) -> List[str]:
        """Generate torchrun command arguments."""
        args = [
            f"--nproc_per_node={self.nproc_per_node}",
            f"--nnodes={self.nnodes}",
            f"--node_rank={self.node_rank}",
            f"--master_addr={self.master_addr}",
            f"--master_port={self.master_port}",
        ]
        if self.use_env:
            args.append("--use-env")
        return args

    def to_torchrun_command(self, script: str, script_args: Optional[List[str]] = None) -> str:
        """Generate complete torchrun command."""
        cmd_parts = ["torchrun"] + self.to_torchrun_args() + [script]
        if script_args:
            cmd_parts.extend(script_args)
        return " ".join(cmd_parts)


class ConfigGenerator:
    """Generate optimal configurations for AMD Instinct GPUs."""

    def __init__(self, gpu_model: str = "MI300X", workload: WorkloadType = WorkloadType.INFERENCE):
        self.gpu_model = gpu_model.upper()
        self.workload = workload
        self._specs = AMD_GPU_ARCHITECTURES.get(self.gpu_model, {})

    def generate_pytorch_config(
        self,
        precision: PrecisionType = PrecisionType.BF16,
        num_gpus: int = 1,
        compile_model: bool = True,
        custom_env: Optional[Dict[str, str]] = None,
    ) -> PyTorchConfig:
        """Generate optimal PyTorch configuration."""
        config = PyTorchConfig()

        # Base environment variables
        config.env_vars = dict(RECOMMENDED_ENV_VARS)

        # GPU-specific settings
        if self.gpu_model == "MI300X":
            config.env_vars["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
            config.env_vars["GPU_MAX_HW_QUEUES"] = "8"
            config.env_vars["HSA_ENABLE_SDMA"] = "0"
        elif self.gpu_model in ("MI250X", "MI250", "MI210"):
            config.env_vars["HSA_OVERRIDE_GFX_VERSION"] = "9.0a"
        elif self.gpu_model == "MI100":
            config.env_vars["HSA_OVERRIDE_GFX_VERSION"] = "9.0a"

        # Memory settings
        config.expandable_segments = True
        config.env_vars["PYTORCH_HIP_ALLOC_CONF"] = "expandable_segments:True"
        config.env_vars["PYTORCH_CUDA_ALLOC_CONF"] = f"max_split_size_mb:{config.max_split_size_mb}"

        # Precision settings
        if precision == PrecisionType.BF16:
            config.allow_tf32 = True
            config.matmul_precision = "high"
        elif precision == PrecisionType.FP16:
            config.allow_tf32 = False
            config.matmul_precision = "high"
        elif precision == PrecisionType.FP32:
            config.allow_tf32 = False
            config.matmul_precision = "highest"
        elif precision == PrecisionType.FP8:
            config.allow_tf32 = True
            config.matmul_precision = "medium"

        # Compile settings
        if compile_model:
            config.torch_compile_mode = "max-autotune"
            config.torch_compile_backend = "inductor"
        else:
            config.torch_compile_mode = ""
            config.torch_compile_backend = ""

        # Workload-specific settings
        if self.workload == WorkloadType.TRAINING:
            config.benchmark = True
            config.deterministic = False
            config.memory_fraction = 0.85
        elif self.workload == WorkloadType.INFERENCE:
            config.benchmark = True
            config.deterministic = False
            config.memory_fraction = 0.95
        elif self.workload == WorkloadType.SERVING:
            config.benchmark = True
            config.deterministic = False
            config.memory_fraction = 0.95
            config.env_vars["GPU_MAX_HW_QUEUES"] = "4"

        # Multi-GPU settings
        if num_gpus > 1:
            devices = ",".join(str(i) for i in range(num_gpus))
            config.env_vars["HIP_VISIBLE_DEVICES"] = devices
            config.env_vars["CUDA_VISIBLE_DEVICES"] = ""  # Disable CUDA

        # Merge custom env vars
        if custom_env:
            config.env_vars.update(custom_env)

        return config

    def generate_rocm_config(self, num_gpus: int = 1) -> ROCmConfig:
        """Generate ROCm-specific configuration."""
        config = ROCmConfig()

        if num_gpus > 0:
            config.hip_visible_devices = ",".join(str(i) for i in range(num_gpus))

        if self.gpu_model == "MI300X":
            config.hsa_override_gfx_version = "11.0.0"
            config.gpu_max_hw_queues = 8
            config.hsa_enable_sdma = 0
            config.use_hipblaslt = True
        elif self.gpu_model in ("MI250X", "MI250", "MI210"):
            config.hsa_override_gfx_version = "9.0a"
            config.gpu_max_hw_queues = 4

        return config

    def generate_launch_config(
        self,
        num_gpus: int = 1,
        num_nodes: int = 1,
        master_addr: str = "localhost",
        master_port: int = 29500,
    ) -> LaunchConfig:
        """Generate distributed training launch configuration."""
        return LaunchConfig(
            nproc_per_node=num_gpus,
            nnodes=num_nodes,
            master_addr=master_addr,
            master_port=master_port,
            backend="nccl",
        )

    def generate_docker_env(self, num_gpus: int = 1) -> str:
        """Generate Docker environment file content."""
        pytorch_config = self.generate_pytorch_config(num_gpus=num_gpus)
        lines = [
            "# AMD Instinct ML Toolkit - Docker Environment",
            f"# Generated for {self.gpu_model} ({num_gpus} GPU(s))",
            f"# Workload: {self.workload.value}",
            "",
        ]
        for key, value in sorted(pytorch_config.env_vars.items()):
            if value:  # Skip empty values
                lines.append(f"{key}={value}")
        return "\n".join(lines)

    def generate_docker_run_command(
        self,
        num_gpus: int = 1,
        image: str = "rocm/pytorch:latest",
        mounts: Optional[Dict[str, str]] = None,
    ) -> str:
        """Generate Docker run command."""
        parts = ["docker run --rm -it"]

        # GPU access
        parts.append("--device=/dev/kfd")
        parts.append("--device=/dev/dri")
        parts.append("--group-add video")
        parts.append("--shm-size=64G")

        # Environment
        config = self.generate_pytorch_config(num_gpus=num_gpus)
        for key, value in config.env_vars.items():
            if value:
                parts.append(f'-e {key}="{value}"')

        # Mounts
        if mounts:
            for host, container in mounts.items():
                parts.append(f"-v {host}:{container}")

        parts.append(image)
        return " \\\n  ".join(parts)

    def generate_conda_setup(self, rocm_version: str = "6.0") -> str:
        """Generate conda environment setup script."""
        lines = [
            "#!/bin/bash",
            "# AMD Instinct ML Toolkit - Conda Environment Setup",
            f"# ROCm {rocm_version} + PyTorch",
            "",
            "set -e",
            "",
            "# Create conda environment",
            "conda create -n amd-ml python=3.10 -y",
            "conda activate amd-ml",
            "",
            "# Install PyTorch with ROCm support",
            f"pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm{rocm_version.replace('.', '')}",
            "",
            "# Install additional packages",
            "pip install transformers accelerate",
            "pip install vllm  # For model serving",
            "pip install deepspeed  # For distributed training",
            "",
            "# Install AMD Instinct ML Toolkit",
            "pip install amd-instinct-ml-toolkit",
            "",
            "echo 'Environment setup complete!'",
            "echo 'Activate with: conda activate amd-ml'",
        ]
        return "\n".join(lines)

    def generate_systemd_service(
        self,
        model_name: str,
        num_gpus: int = 1,
        port: int = 8000,
        service_name: str = "vllm-server",
    ) -> str:
        """Generate systemd service file for model serving."""
        env_config = self.generate_pytorch_config(
            num_gpus=num_gpus,
            workload=WorkloadType.SERVING,
        )
        env_lines = "\n".join(
            f'Environment="{k}={v}"' for k, v in env_config.env_vars.items() if v
        )

        return f"""[Unit]
Description=vLLM Server - {model_name}
After=network.target

[Service]
Type=simple
User=root
{env_lines}
ExecStart=/opt/conda/envs/amd-ml/bin/python -m vllm.entrypoints.openai.api_server \\
    --model {model_name} \\
    --dtype bfloat16 \\
    --tensor-parallel-size {num_gpus} \\
    --max-model-len 4096 \\
    --port {port} \\
    --host 0.0.0.0
Restart=always
RestartSec=10
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target"""


def generate_config(
    gpu_model: str = "MI300X",
    workload: str = "inference",
    precision: str = "bf16",
    num_gpus: int = 1,
) -> PyTorchConfig:
    """Convenience function to generate configuration."""
    wl = WorkloadType(workload)
    prec = PrecisionType(precision)
    gen = ConfigGenerator(gpu_model=gpu_model, workload=wl)
    return gen.generate_pytorch_config(precision=prec, num_gpus=num_gpus)
