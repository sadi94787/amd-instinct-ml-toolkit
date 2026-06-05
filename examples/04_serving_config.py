"""
Example: Model Serving Configuration

This example shows how to generate optimized serving configurations
for vLLM and SGLang on AMD Instinct GPUs.
"""

from amd_instinct_toolkit import ServingOptimizer
from amd_instinct_toolkit.serving import generate_serving_config


def main():
    print("AMD Instinct ML Toolkit - Serving Configuration Example")
    print("=" * 60)

    # Create optimizer for 8x MI300X
    optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=8)

    # Generate vLLM config for Llama-2-70B
    print("\n🚀 vLLM Config - Llama-2-70B (8x MI300X):")
    vllm_config = optimizer.generate_vllm_config(
        model="meta-llama/Llama-2-70b-hf",
        max_model_len=4096,
    )
    print(f"\n  Model: {vllm_config.model}")
    print(f"  TP Size: {vllm_config.tensor_parallel_size}")
    print(f"  Dtype: {vllm_config.dtype}")
    print(f"  Max Model Len: {vllm_config.max_model_len}")
    print(f"  GPU Memory Util: {vllm_config.gpu_memory_utilization}")
    print(f"  Max Num Seqs: {vllm_config.max_num_seqs}")
    print(f"  Chunked Prefill: {vllm_config.enable_chunked_prefill}")

    print("\n  CLI Command:")
    print(vllm_config.to_command())

    # Generate SGLang config
    print("\n\n🚀 SGLang Config - Llama-2-70B (8x MI300X):")
    sglang_config = optimizer.generate_sglang_config(
        model="meta-llama/Llama-2-70b-hf",
        max_model_len=4096,
    )
    print(f"\n  Model: {sglang_config.model_path}")
    print(f"  TP Size: {sglang_config.tp_size}")
    print(f"  Dtype: {sglang_config.dtype}")
    print(f"  Max Model Len: {sglang_config.max_model_len}")
    print(f"  Mem Fraction: {sglang_config.mem_fraction_static}")
    print(f"  Max Running: {sglang_config.max_running_requests}")

    print("\n  CLI Command:")
    print(sglang_config.to_command())

    # Docker command
    print("\n\n🐳 Docker Run Command (vLLM):")
    print(vllm_config.to_docker_command())

    # Get recommendations
    print("\n\n📊 Serving Recommendations:")
    models = [
        ("Llama-2-7B", 7.0),
        ("Llama-2-13B", 13.0),
        ("Llama-2-70B", 70.0),
        ("Mixtral-8x7B", 47.0),
    ]

    for name, params in models:
        for use_case in ["latency", "balanced", "throughput"]:
            recs = optimizer.get_serving_recommendations(params, target_use_case=use_case)
            print(f"\n  {name} ({use_case}):")
            print(f"    TP Size: {recs['configs']['vllm']['tensor_parallel_size']}")
            print(f"    Max Batch: {recs['max_batch_size']}")
            print(f"    Quantization: {recs['quantization']}")

    # Generate benchmark script
    print("\n\n📝 Benchmark Script:")
    script = optimizer.generate_benchmark_script(
        model="meta-llama/Llama-2-70b-hf",
        url="http://localhost:8000",
    )
    print(script[:500] + "\n...")

    # Nginx config
    print("\n🌐 Nginx Load Balancer Config:")
    print(optimizer.generate_nginx_config())

    # Single GPU configs
    print("\n\n🔧 Single GPU Config (1x MI300X):")
    single_optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=1)
    single_config = single_optimizer.generate_vllm_config(
        model="meta-llama/Llama-2-7b-hf",
    )
    print(f"  TP Size: {single_config.tensor_parallel_size}")
    print(f"  Max Num Seqs: {single_config.max_num_seqs}")


if __name__ == "__main__":
    main()
