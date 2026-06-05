"""
Example: Multi-GPU Training Configuration

This example demonstrates multi-GPU training configuration generation
for AMD Instinct GPUs with various strategies.
"""

from amd_instinct_toolkit import MultiGPUConfigurator
from amd_instinct_toolkit.multi_gpu import (
    DistributedStrategy,
    get_recommended_batch_size,
)


def main():
    print("AMD Instinct ML Toolkit - Multi-GPU Training Example")
    print("=" * 60)

    # Create configurator for 8x MI300X
    configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8, num_nodes=1)

    # Strategy recommendations for different model sizes
    print("\n📊 Recommended Strategies:")
    print("-" * 50)
    models = [
        ("Llama-3-8B", 8.0),
        ("Llama-2-13B", 13.0),
        ("Llama-2-70B", 70.0),
        ("Mixtral-8x7B", 47.0),
        ("Mixtral-8x22B", 141.0),
    ]

    for name, params in models:
        strategy = configurator.recommend_strategy(model_params_b=params)
        print(f"  {name} ({params}B params): {strategy}")

    # Generate FSDP config for Llama-2-70B
    print("\n\n🔄 FSDP Configuration - Llama-2-70B:")
    config = configurator.generate_config(
        model_name="meta-llama/Llama-2-70b-hf",
        strategy=DistributedStrategy.FSDP,
        model_params_b=70.0,
        batch_size_per_gpu=1,
        gradient_accumulation_steps=4,
        max_seq_length=2048,
        learning_rate=2e-5,
        num_epochs=3,
    )

    print(f"  Strategy: {config.strategy}")
    print(f"  Total batch size: {config.total_batch_size}")
    print(f"  World size: {config.world_size}")
    print(f"  Precision: {config.precision}")
    print(f"  Gradient accumulation: {config.gradient_accumulation_steps}")

    fsdp_config = configurator.generate_fsdp_config(config)
    print(f"\n  FSDP Config:")
    for key, value in fsdp_config["fsdp_config"].items():
        print(f"    {key}: {value}")

    # Generate DeepSpeed ZeRO-3 config
    print("\n\n⚡ DeepSpeed ZeRO-3 Configuration:")
    ds_config = configurator.generate_config(
        model_name="meta-llama/Llama-2-70b-hf",
        strategy=DistributedStrategy.DEEPSPEED_Z3,
        model_params_b=70.0,
        batch_size_per_gpu=1,
    )

    ds_json = configurator.generate_deepspeed_config(ds_config)
    print(f"  Stage: {ds_json['zero_optimization']['stage']}")
    print(f"  BF16: {ds_json.get('bf16', {}).get('enabled', False)}")
    print(f"  Offload optimizer: {'offload_optimizer' in ds_json['zero_optimization']}")
    print(f"  Offload params: {'offload_param' in ds_json['zero_optimization']}")

    # Generate Accelerate config
    print("\n\n🤗 HuggingFace Accelerate Config:")
    accel_config = configurator.generate_accelerate_config(config)
    for key, value in accel_config.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")

    # Generate environment file
    print("\n\n📄 Environment File:")
    print(configurator.generate_env_file(config))

    # Generate torchrun command
    print("\n\n🚀 torchrun Command:")
    print(configurator.generate_torchrun_command(config, "train.py"))

    # Batch size recommendations
    print("\n\n📊 Batch Size Recommendations:")
    for model_name, params in models:
        recs = get_recommended_batch_size(
            model_params_b=params,
            gpu_model="MI300X",
            num_gpus=8,
        )
        print(f"\n  {model_name}:")
        print(f"    Max batch/GPU: {recs['max_batch_per_gpu']}")
        print(f"    Recommended batch/GPU: {recs['recommended_batch_per_gpu']}")
        print(f"    Recommended grad accum: {recs['recommended_gradient_accumulation']}")
        print(f"    Model memory: {recs['model_memory_gb']:.1f} GB")

    # Training time estimation
    print("\n\n⏱️ Training Time Estimates (8x MI300X):")
    for model_name, params in models:
        est = configurator.estimate_training_time(
            model_params_b=params,
            dataset_size=100000,
            batch_size_per_gpu=4,
            gradient_accumulation_steps=4,
            num_epochs=3,
        )
        print(f"\n  {model_name}:")
        print(f"    Total steps: {est['total_steps']:,}")
        print(f"    Throughput: {est['effective_throughput_tok_s']:,.0f} tok/s")
        print(f"    Time: {est['estimated_time_hours']:.1f} hours")


if __name__ == "__main__":
    main()
