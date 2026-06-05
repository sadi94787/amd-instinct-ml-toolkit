"""
Example: ROCm Environment Detection and Health Check

This example demonstrates how to detect and validate your ROCm environment
for AMD Instinct GPU workloads.
"""

from amd_instinct_toolkit import ROCmDetector


def main():
    print("AMD Instinct ML Toolkit - ROCm Detection Example")
    print("=" * 55)

    # Create detector
    detector = ROCmDetector(verbose=True)

    # Run full detection
    info = detector.detect()

    # Print comprehensive report
    print(info.summary())

    # Programmatic access to information
    if info.is_installed:
        print(f"\nROCm version: {info.version}")
        print(f"ROCm path: {info.rocm_path}")
        print(f"HIP version: {info.hip_version}")

    if info.gpus:
        print(f"\nDetected {info.gpu_count} GPU(s):")
        for gpu in info.gpus:
            print(f"\n  GPU {gpu.index}: {gpu.name}")
            print(f"    VRAM: {gpu.vram_total_gb} GB")
            if gpu.temperature_c > 0:
                print(f"    Temperature: {gpu.temperature_c}°C")
            if gpu.known_specs:
                print(f"    Architecture: {gpu.known_specs['architecture']}")
                print(f"    BF16 TFLOPS: {gpu.known_specs['bf16_tflops']}")

    if info.environment_issues:
        print(f"\n⚠️  Issues found ({len(info.environment_issues)}):")
        for issue in info.environment_issues:
            print(f"  • {issue}")

    if info.recommendations:
        print(f"\n💡 Recommendations ({len(info.recommendations)}):")
        for rec in info.recommendations:
            print(f"  • {rec}")

    # Quick check (lightweight)
    print(f"\nQuick ROCm check: {'✅ Available' if detector.quick_check() else '❌ Not available'}")

    # Save report as JSON
    import json
    with open("rocm_report.json", "w") as f:
        json.dump(info.to_dict(), f, indent=2)
    print("\nFull report saved to rocm_report.json")


if __name__ == "__main__":
    main()
