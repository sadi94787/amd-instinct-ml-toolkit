"""
Multi-GPU training configuration for AMD Instinct GPUs.

Generates optimized configurations for distributed training with
FSDP, DeepSpeed, and other multi-GPU strategies on AMD hardware.
"""

import os
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dataclasses import dataclass, field, asdict

from .utils import AMD_GPU_ARCHITECTURES

logger = logging.getLogger(__name__)


class DistributedStrategy:
    """Supported distributed training strategies."""
    DDP = "ddp"
    FSDP = "fsdp"
    DEEPSPEED_Z2 = "deepspeed_z2"
    DEEPSPEED_Z3 = "deepspeed_z3"
    DEEPSPEED_Z3_OFFLOAD = "deepspeed_z3_offload"
    FSDP_SHARD_GRAD = "fsdp_shard_grad"
    FSDP_FULL_SHARD = "fsdp_full_shard"


@dataclass
class TrainingConfig:
    """Multi-GPU training configuration."""

    # Basic settings
    model_name: str = ""
    num_gpus: int = 1
    num_nodes: int = 1
    strategy: str = DistributedStrategy.FSDP
    precision: str = "bf16"

    # Training hyperparameters
    batch_size_per_gpu: int = 1
    gradient_accumulation_steps: int = 1
    learning_rate: float = 2e-5
    max_seq_length: int = 2048
    num_epochs: int = 3
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # FSDP settings
    fsdp_transformer_layer_cls: str = "LlamaDecoderLayer"
    fsdp_auto_wrap_policy: str = "transformer_based_wrap"
    fsdp_sharding_strategy: int = 1  # FULL_SHARD
    fsdp_cpu_offload: bool = False
    fsdp_backward_prefetch: str = "BACKWARD_PRE"
    fsdp_forward_prefetch: bool = True
    fsdp_use_orig_params: bool = True
    fsdp_sync_module_states: bool = True
    fsdp_activation_checkpointing: bool = True

    # DeepSpeed settings
    deepspeed_stage: int = 2
    deepspeed_offload_optimizer: bool = False
    deepspeed_offload_params: bool = False
    deepspeed_zero3_init: bool = False
    deepspeed_fp16: bool = False
    deepspeed_bf16: bool = True

    # Environment
    master_addr: str = "localhost"
    master_port: int = 29500
    nccl_socket_ifname: str = "eth0"

    @property
    def total_batch_size(self) -> int:
        return self.batch_size_per_gpu * self.num_gpus * self.gradient_accumulation_steps

    @property
    def world_size(self) -> int:
        return self.num_gpus * self.num_nodes

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class MultiGPUConfigurator:
    """Generate multi-GPU training configurations for AMD Instinct GPUs."""

    def __init__(
        self,
        gpu_model: str = "MI300X",
        num_gpus: int = 8,
        num_nodes: int = 1,
    ):
        self.gpu_model = gpu_model.upper()
        self.num_gpus = num_gpus
        self.num_nodes = num_nodes
        self._specs = AMD_GPU_ARCHITECTURES.get(self.gpu_model, {})

    def recommend_strategy(
        self,
        model_params_b: float,
        batch_size: int = 1,
        seq_length: int = 2048,
    ) -> str:
        """Recommend distributed training strategy based on model size."""
        vram_per_gpu = self._specs.get("vram_gb", 192)
        total_vram = vram_per_gpu * self.num_gpus

        # Estimate memory needed
        model_memory_gb = model_params_b * 2  # FP16/BF16 weights
        optimizer_memory_gb = model_memory_gb * 2  # Adam states
        gradient_memory_gb = model_memory_gb
        activation_memory_gb = (
            batch_size * seq_length * 8192 * 32 * 4 / (1024 ** 3)
        )

        total_needed = model_memory_gb + optimizer_memory_gb + gradient_memory_gb + activation_memory_gb

        if total_needed <= vram_per_gpu * 0.8:
            return DistributedStrategy.DDP
        elif total_needed <= total_vram * 0.8:
            return DistributedStrategy.FSDP
        elif total_needed <= total_vram * 1.5:
            return DistributedStrategy.DEEPSPEED_Z3
        else:
            return DistributedStrategy.DEEPSPEED_Z3_OFFLOAD

    def generate_config(
        self,
        model_name: str = "",
        strategy: Optional[str] = None,
        model_params_b: float = 7.0,
        batch_size_per_gpu: int = 1,
        gradient_accumulation_steps: int = 1,
        max_seq_length: int = 2048,
        learning_rate: float = 2e-5,
        num_epochs: int = 3,
        precision: str = "bf16",
    ) -> TrainingConfig:
        """Generate complete training configuration."""
        if strategy is None:
            strategy = self.recommend_strategy(model_params_b, batch_size_per_gpu, max_seq_length)

        config = TrainingConfig(
            model_name=model_name,
            num_gpus=self.num_gpus,
            num_nodes=self.num_nodes,
            strategy=strategy,
            precision=precision,
            batch_size_per_gpu=batch_size_per_gpu,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            max_seq_length=max_seq_length,
            num_epochs=num_epochs,
        )

        # Strategy-specific settings
        if strategy == DistributedStrategy.FSDP:
            config.fsdp_sharding_strategy = 1  # FULL_SHARD
            config.fsdp_cpu_offload = False
            config.fsdp_activation_checkpointing = True
            config.fsdp_use_orig_params = True
        elif strategy == DistributedStrategy.DEEPSPEED_Z2:
            config.deepspeed_stage = 2
            config.deepspeed_offload_optimizer = False
            config.deepspeed_bf16 = (precision == "bf16")
            config.deepspeed_fp16 = (precision == "fp16")
        elif strategy == DistributedStrategy.DEEPSPEED_Z3:
            config.deepspeed_stage = 3
            config.deepspeed_offload_optimizer = False
            config.deepspeed_zero3_init = True
            config.deepspeed_bf16 = (precision == "bf16")
        elif strategy == DistributedStrategy.DEEPSPEED_Z3_OFFLOAD:
            config.deepspeed_stage = 3
            config.deepspeed_offload_optimizer = True
            config.deepspeed_offload_params = True
            config.deepspeed_zero3_init = True
            config.deepspeed_bf16 = (precision == "bf16")

        return config

    def generate_fsdp_config(self, config: TrainingConfig) -> Dict[str, Any]:
        """Generate FSDP configuration dictionary."""
        return {
            "fsdp_config": {
                "transformer_layer_cls_to_replace": config.fsdp_transformer_layer_cls,
                "fsdp_auto_wrap_policy": config.fsdp_auto_wrap_policy,
                "fsdp_sharding_strategy": config.fsdp_sharding_strategy,
                "fsdp_cpu_offload": config.fsdp_cpu_offload,
                "fsdp_backward_prefetch": config.fsdp_backward_prefetch,
                "fsdp_forward_prefetch": config.fsdp_forward_prefetch,
                "fsdp_use_orig_params": config.fsdp_use_orig_params,
                "fsdp_sync_module_states": config.fsdp_sync_module_states,
                "activation_checkpointing": config.fsdp_activation_checkpointing,
            }
        }

    def generate_deepspeed_config(self, config: TrainingConfig) -> Dict[str, Any]:
        """Generate DeepSpeed configuration dictionary."""
        ds_config: Dict[str, Any] = {
            "train_micro_batch_size_per_gpu": config.batch_size_per_gpu,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "gradient_clipping": config.max_grad_norm,
            "steps_per_print": 100,
            "wall_clock_breakdown": False,
        }

        # Optimizer
        ds_config["optimizer"] = {
            "type": "AdamW",
            "params": {
                "lr": config.learning_rate,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": config.weight_decay,
            },
        }

        # Scheduler
        ds_config["scheduler"] = {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": config.learning_rate,
                "warmup_num_steps": config.warmup_steps,
                "total_num_steps": 10000,  # Adjust based on dataset
            },
        }

        # Zero optimization
        zero_config: Dict[str, Any] = {
            "stage": config.deepspeed_stage,
            "allgather_partitions": True,
            "allgather_bucket_size": 2e8,
            "overlap_comm": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 2e8,
            "contiguous_gradients": True,
        }

        if config.deepspeed_offload_optimizer:
            zero_config["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": True,
            }

        if config.deepspeed_offload_params:
            zero_config["offload_param"] = {
                "device": "cpu",
                "pin_memory": True,
            }

        if config.deepspeed_zero3_init:
            zero_config["zero3_init_flag"] = True
            zero_config["zero3_max_live_parameters"] = 1e9
            zero_config["zero3_max_reuse_distance"] = 1e9

        ds_config["zero_optimization"] = zero_config

        # Precision
        if config.deepspeed_bf16:
            ds_config["bf16"] = {"enabled": True}
        elif config.deepspeed_fp16:
            ds_config["fp16"] = {
                "enabled": True,
                "loss_scale": 0,
                "loss_scale_window": 1000,
                "initial_scale_power": 16,
                "hysteresis": 2,
                "min_loss_scale": 1,
            }

        # Activation checkpointing
        ds_config["activation_checkpointing"] = {
            "partition_activations": True,
            "cpu_checkpointing": False,
            "contiguous_memory_optimization": True,
            "number_checkpoints": None,
            "synchronize_checkpoint_boundary": False,
        }

        return ds_config

    def generate_torchrun_command(self, config: TrainingConfig, script: str) -> str:
        """Generate torchrun command for distributed training."""
        env_vars = self._generate_env_vars(config)
        env_prefix = " ".join(f'{k}="{v}"' for k, v in env_vars.items() if v)

        cmd_parts = [
            env_prefix,
            "torchrun",
            f"--nproc_per_node={config.num_gpus}",
            f"--nnodes={config.num_nodes}",
            f"--master_addr={config.master_addr}",
            f"--master_port={config.master_port}",
            script,
        ]
        return " \\\n  ".join(p for p in cmd_parts if p)

    def generate_accelerate_config(self, config: TrainingConfig) -> Dict[str, Any]:
        """Generate HuggingFace Accelerate configuration."""
        accel_config: Dict[str, Any] = {
            "compute_environment": "LOCAL_MACHINE",
            "distributed_type": "FSDP" if "fsdp" in config.strategy else "DEEPSPEED",
            "downcast_bf16": "no",
            "machine_rank": 0,
            "main_training_function": "main",
            "mixed_precision": config.precision,
            "num_machines": config.num_nodes,
            "num_processes": config.world_size,
            "rdzv_backend": "static",
            "same_network": True,
            "tpu_env": [],
            "tpu_use_cluster": False,
            "tpu_use_sudo": False,
            "use_cpu": False,
        }

        if "fsdp" in config.strategy:
            accel_config["fsdp_config"] = {
                "fsdp_auto_wrap_policy": config.fsdp_auto_wrap_policy,
                "fsdp_backward_prefetch": config.fsdp_backward_prefetch,
                "fsdp_cpu_offload": config.fsdp_cpu_offload,
                "fsdp_forward_prefetch": config.fsdp_forward_prefetch,
                "fsdp_offload_params": False,
                "fsdp_sharding_strategy": config.fsdp_sharding_strategy,
                "fsdp_state_dict_type": "FULL_STATE_DICT",
                "fsdp_sync_module_states": config.fsdp_sync_module_states,
                "fsdp_use_orig_params": config.fsdp_use_orig_params,
                "fsdp_transformer_layer_cls_to_replace": config.fsdp_transformer_layer_cls,
            }
        elif "deepspeed" in config.strategy:
            accel_config["deepspeed_config"] = self.generate_deepspeed_config(config)

        return accel_config

    def _generate_env_vars(self, config: TrainingConfig) -> Dict[str, str]:
        """Generate environment variables for distributed training."""
        env = {
            "MASTER_ADDR": config.master_addr,
            "MASTER_PORT": str(config.master_port),
            "WORLD_SIZE": str(config.world_size),
            "NCCL_SOCKET_IFNAME": config.nccl_socket_ifname,
            "NCCL_IB_DISABLE": "0",
            "NCCL_P2P_LEVEL": "NVL",
            "HSA_OVERRIDE_GFX_VERSION": "11.0.0" if self.gpu_model == "MI300X" else "9.0a",
            "HIP_VISIBLE_DEVICES": ",".join(str(i) for i in range(self.num_gpus)),
            "CUDA_VISIBLE_DEVICES": "",
            "GPU_MAX_HW_QUEUES": "8",
            "HSA_ENABLE_SDMA": "0",
            "PYTORCH_HIP_ALLOC_CONF": "expandable_segments:True",
        }
        return env

    def generate_env_file(self, config: TrainingConfig) -> str:
        """Generate .env file content."""
        env = self._generate_env_vars(config)
        lines = [
            "# AMD Instinct ML Toolkit - Multi-GPU Training Environment",
            f"# {self.gpu_model} x {self.num_gpus} GPUs",
            f"# Strategy: {config.strategy}",
            "",
        ]
        for key, value in sorted(env.items()):
            lines.append(f'{key}="{value}"')
        return "\n".join(lines)

    def estimate_training_time(
        self,
        model_params_b: float,
        dataset_size: int,
        batch_size_per_gpu: int,
        gradient_accumulation_steps: int = 1,
        num_epochs: int = 3,
        tokens_per_second_per_gpu: float = 1000.0,
    ) -> Dict[str, Any]:
        """Estimate training time."""
        total_tokens = dataset_size * 2048  # Assume avg 2048 tokens per sample
        total_steps = (dataset_size * num_epochs) // (
            batch_size_per_gpu * self.num_gpus * gradient_accumulation_steps
        )
        effective_throughput = tokens_per_second_per_gpu * self.num_gpus
        total_seconds = (total_tokens * num_epochs) / effective_throughput

        return {
            "total_tokens": total_tokens,
            "total_steps": total_steps,
            "effective_throughput_tok_s": effective_throughput,
            "estimated_time_seconds": total_seconds,
            "estimated_time_hours": total_seconds / 3600,
            "estimated_time_days": total_seconds / 86400,
            "num_gpus": self.num_gpus,
            "world_size": self.world_size,
        }


def get_recommended_batch_size(
    model_params_b: float,
    gpu_model: str = "MI300X",
    num_gpus: int = 8,
    seq_length: int = 2048,
    precision: str = "bf16",
) -> Dict[str, int]:
    """Get recommended batch sizes for a model."""
    specs = AMD_GPU_ARCHITECTURES.get(gpu_model, {})
    vram_gb = specs.get("vram_gb", 192)

    # Rough estimates
    model_memory_gb = model_params_b * 2  # BF16 weights
    available_per_gpu = vram_gb * 0.8 - model_memory_gb

    # Activation memory per sample
    activation_per_sample_gb = seq_length * 8192 * 32 * 4 / (1024 ** 3)

    max_batch = max(1, int(available_per_gpu / activation_per_sample_gb))

    return {
        "max_batch_per_gpu": max_batch,
        "recommended_batch_per_gpu": max(1, max_batch // 2),
        "recommended_gradient_accumulation": max(1, 8 // max(1, max_batch // 2)),
        "total_vram_gb": vram_gb * num_gpus,
        "model_memory_gb": model_memory_gb,
    }
