"""
Example: Generate Optimal PyTorch Configuration

This example shows how to generate and apply optimal PyTorch/ROCm
configurations for AMD Instinct GPUs.
"""

from amd_instinct_toolkit import ConfigGenerator
from amd_instinct_toolkit.config_gen import PrecisionType, WorkloadType


def main():
    print("AMD Instinct ML Toolkit - Configuration Generator Example")
    print("=" * 60)

    # Generate config for MI300X inference
    gen = ConfigGenerator(gpu_model="MI300X", workload=WorkloadType.INFERENCE)

    # BF16 inference config
    config = gen.generate_pytorch_config(
        precision=PrecisionType.BF16,
        num_gpus=1,
        compile_model=True,
    )

    print("\n📋 Environment Variables:")
    for key, value in sorted(config.env_vars.items()):
        if value:
            print(f"  {key}={value}")

    print(f"\n🔧 PyTorch Settings:")
    print(f"  Compile mode: {config.torch_compile_mode}")
    print(f"  Compile backend: {config.torch_compile_backend}")
    print(f"  Allow TF32: {config.allow_tf32}")
    print(f"  Matmul precision: {config.matmul_precision}")
    print(f"  Expandable segments: {config.expandable_segments}")

    # Generate shell export script
    print("\n📄 Shell Export Script:")
    print(config.generate_env_export())

    # Generate Docker environment
    print("\n🐳 Docker Environment:")
    print(gen.generate_docker_env(num_gpus=8))

    # Generate launch config for distributed training
    launch = gen.generate_launch_config(num_gpus=8)
    print("\n🚀 torchrun Command:")
    print(launch.to_torchrun_command("train.py", ["--model", "llama-70b"]))

    # Generate conda setup script
    print("\n📦 Conda Setup Script:")
    print(gen.generate_conda_setup(rocm_version="6.0"))

    # Multi-GPU inference config
    print("\n🔄 Multi-GPU Inference Config (8x MI300X):")
    config_8gpu = gen.generate_pytorch_config(
        precision=PrecisionType.BF16,
        num_gpus=8,
    )
    print(f"  HIP_VISIBLE_DEVICES: {config_8gpu.env_vars.get('HIP_VISIBLE_DEVICES', 'N/A')}")

    # Training config
    print("\n🏋️ Training Config:")
    train_gen = ConfigGenerator(gpu_model="MI300X", workload=WorkloadType.TRAINING)
    train_config = train_gen.generate_pytorch_config(
        precision=PrecisionType.BF16,
        num_gpus=8,
    )
    print(f"  Memory fraction: {train_config.memory_fraction}")
    print(f"  Benchmark: {train_config.benchmark}")
    print(f"  Deterministic: {train_config.deterministic}")

    # Docker run command
    print("\n🐳 Docker Run Command:")
    print(gen.generate_docker_run_command(num_gpus=4))

    # Systemd service
    print("\n⚙️ Systemd Service (vLLM):")
    print(gen.generate_systemd_service(
        model_name="meta-llama/Llama-2-70b-hf",
        num_gpus=8,
        port=8000,
    ))


if __name__ == "__main__":
    main()
