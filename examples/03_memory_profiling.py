"""
Example: GPU Memory Profiling and Estimation

This example demonstrates memory profiling utilities for AMD Instinct GPUs.
"""

from amd_instinct_toolkit import MemoryProfiler, MemorySnapshot
from amd_instinct_toolkit.memory_profiler import estimate_model_memory


def main():
    print("AMD Instinct ML Toolkit - Memory Profiling Example")
    print("=" * 55)

    # Estimate memory for popular models
    models = [
        ("llama-8b", "bf16", 1, True),
        ("llama-8b", "bf16", 32, True),
        ("llama-70b", "bf16", 1, True),
        ("llama-70b", "bf16", 1, False),
        ("mixtral-8x7b", "bf16", 1, True),
        ("mixtral-8x22b", "bf16", 1, False),
    ]

    print("\n📊 Memory Estimates for MI300X (192GB VRAM):")
    print("-" * 70)
    print(f"{'Model':<20} {'Precision':<8} {'Batch':<6} {'Training':<9} {'Total (GB)':<12} {'Fits 192GB?'}")
    print("-" * 70)

    for model, precision, batch, training in models:
        try:
            estimates = estimate_model_memory(
                model, precision=precision, batch_size=batch, training=training
            )
            total = estimates["total_with_overhead_gb"]
            fits = "✅ Yes" if total <= 192 * 0.9 else "❌ No"
            mode = "Train" if training else "Infer"
            print(f"{model:<20} {precision:<8} {batch:<6} {mode:<9} {total:<12.1f} {fits}")
        except Exception as e:
            print(f"{model:<20} {precision:<8} {batch:<6} {'N/A':<9} Error: {e}")

    # Detailed breakdown for a specific model
    print("\n\n📋 Detailed Breakdown: Llama-2-70B (Training, BF16, batch=1):")
    estimates = estimate_model_memory("llama-70b", precision="bf16", batch_size=1, training=True)
    for key, value in estimates.items():
        print(f"  {key}: {value:.2f} GB")

    # Check if model fits
    print("\n\n🔍 Fit Check:")
    profiler = MemoryProfiler(gpu_index=0)

    models_to_check = [
        ("llama-8b", 1),
        ("llama-70b", 1),
        ("mixtral-8x7b", 1),
        ("mixtral-8x22b", 1),
    ]

    for model, batch in models_to_check:
        try:
            estimates = estimate_model_memory(model, batch_size=batch, training=True)
            total = estimates["total_with_overhead_gb"]
            fits_192 = total <= 192 * 0.9
            fits_80 = total <= 80 * 0.9
            print(f"  {model}:")
            print(f"    Needs: {total:.1f} GB")
            print(f"    MI300X (192GB): {'✅ Fits' if fits_192 else '❌ Too large'}")
            print(f"    H100 (80GB):    {'✅ Fits' if fits_80 else '❌ Too large'}")
        except Exception as e:
            print(f"  {model}: Error - {e}")

    # Memory snapshot example
    print("\n📸 Memory Snapshot Example:")
    snapshot = MemorySnapshot(
        gpu_index=0,
        total_mb=196608,
        used_mb=98304,
        free_mb=98304,
        allocated_mb=95000,
        reserved_mb=100000,
        temperature_c=45.0,
    )
    print(f"  Total: {snapshot.total_gb} GB")
    print(f"  Used:  {snapshot.used_gb} GB")
    print(f"  Free:  {snapshot.free_gb} GB")
    print(f"  Usage: {snapshot.usage_pct}%")
    print(f"  Temp:  {snapshot.temperature_c}°C")


if __name__ == "__main__":
    main()
