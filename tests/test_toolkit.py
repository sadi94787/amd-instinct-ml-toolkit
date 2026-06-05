"""Tests for amd_instinct_toolkit package."""

import pytest
import json
from unittest.mock import patch, MagicMock

from amd_instinct_toolkit import (
    ROCmDetector,
    GPUInfo,
    ROCmInfo,
    ConfigGenerator,
    PyTorchConfig,
    ROCmConfig,
    MemoryProfiler,
    MemorySnapshot,
    BenchmarkRunner,
    BenchmarkResult,
    BenchmarkSuite,
    ServingOptimizer,
    VLLMConfig,
    SGLangConfig,
    MultiGPUConfigurator,
    TrainingConfig,
)
from amd_instinct_toolkit.utils import (
    format_bytes,
    format_duration,
    get_system_info,
    run_command,
    AMD_GPU_ARCHITECTURES,
    RECOMMENDED_ENV_VARS,
)
from amd_instinct_toolkit.config_gen import PrecisionType, WorkloadType, LaunchConfig
from amd_instinct_toolkit.memory_profiler import estimate_model_memory
from amd_instinct_toolkit.multi_gpu import DistributedStrategy, get_recommended_batch_size
from amd_instinct_toolkit.serving import generate_serving_config


class TestUtils:
    """Test utility functions."""

    def test_format_bytes(self):
        assert format_bytes(0) == "0.00 B"
        assert format_bytes(1024) == "1.00 KB"
        assert format_bytes(1024 * 1024) == "1.00 MB"
        assert format_bytes(1024 * 1024 * 1024) == "1.00 GB"
        assert format_bytes(1024 * 1024 * 1024 * 1024) == "1.00 TB"
        assert format_bytes(-1) == "N/A"

    def test_format_duration(self):
        assert "ms" in format_duration(0.5)
        assert "s" in format_duration(30)
        assert "m" in format_duration(120)
        assert "h" in format_duration(7200)
        assert format_duration(-1) == "N/A"

    def test_get_system_info(self):
        info = get_system_info()
        assert "platform" in info
        assert "python_version" in info
        assert "cpu_count" in info

    def test_run_command_success(self):
        rc, stdout, stderr = run_command(["echo", "hello"])
        assert rc == 0
        assert stdout == "hello"

    def test_run_command_not_found(self):
        rc, stdout, stderr = run_command(["nonexistent_command"])
        assert rc == -1

    def test_amd_gpu_architectures(self):
        assert "MI300X" in AMD_GPU_ARCHITECTURES
        assert AMD_GPU_ARCHITECTURES["MI300X"]["vram_gb"] == 192
        assert AMD_GPU_ARCHITECTURES["MI250X"]["vram_gb"] == 128
        assert AMD_GPU_ARCHITECTURES["MI210"]["vram_gb"] == 64

    def test_recommended_env_vars(self):
        assert "HSA_OVERRIDE_GFX_VERSION" in RECOMMENDED_ENV_VARS
        assert "PYTORCH_HIP_ALLOC_CONF" in RECOMMENDED_ENV_VARS
        assert "GPU_MAX_HW_QUEUES" in RECOMMENDED_ENV_VARS


class TestGPUInfo:
    """Test GPUInfo dataclass."""

    def test_basic_properties(self):
        gpu = GPUInfo(
            index=0,
            name="AMD Instinct MI300X",
            vram_total_mb=196608,
            vram_used_mb=49152,
        )
        assert gpu.vram_total_gb == 192.0
        assert gpu.vram_used_gb == 48.0
        assert gpu.vram_usage_pct == 25.0
        assert gpu.is_mi300x is True

    def test_not_mi300x(self):
        gpu = GPUInfo(index=0, name="AMD Instinct MI250X")
        assert gpu.is_mi300x is False

    def test_known_specs(self):
        gpu = GPUInfo(index=0, name="AMD Instinct MI300X")
        specs = gpu.known_specs
        assert specs is not None
        assert specs["vram_gb"] == 192

    def test_summary(self):
        gpu = GPUInfo(
            index=0,
            name="AMD Instinct MI300X",
            vram_total_mb=196608,
            vram_used_mb=49152,
            temperature_c=45.0,
            power_w=300.0,
            power_limit_w=750.0,
        )
        summary = gpu.summary()
        assert "MI300X" in summary
        assert "48.0" in summary
        assert "192.0" in summary

    def test_to_dict(self):
        gpu = GPUInfo(index=0, name="test")
        d = gpu.to_dict()
        assert isinstance(d, dict)
        assert d["index"] == 0
        assert d["name"] == "test"


class TestROCmInfo:
    """Test ROCmInfo dataclass."""

    def test_basic_properties(self):
        info = ROCmInfo()
        assert info.gpu_count == 0
        assert info.total_vram_gb == 0.0
        assert info.has_mi300x is False
        assert info.is_healthy is True  # No issues

    def test_with_gpus(self):
        gpus = [
            GPUInfo(index=0, name="MI300X", vram_total_mb=196608),
            GPUInfo(index=1, name="MI300X", vram_total_mb=196608),
        ]
        info = ROCmInfo(gpus=gpus)
        assert info.gpu_count == 2
        assert info.total_vram_gb == 384.0
        assert info.has_mi300x is True

    def test_summary_format(self):
        info = ROCmInfo(is_installed=True, version="6.0.0")
        summary = info.summary()
        assert "ROCm" in summary
        assert "6.0.0" in summary

    def test_to_json(self):
        info = ROCmInfo(version="6.0.0")
        json_str = info.to_json()
        data = json.loads(json_str)
        assert data["version"] == "6.0.0"


class TestROCmDetector:
    """Test ROCmDetector class."""

    def test_init(self):
        detector = ROCmDetector()
        assert detector.verbose is False
        assert detector._info is None

    def test_quick_check_no_rocm(self):
        detector = ROCmDetector()
        with patch("amd_instinct_toolkit.rocm_detect.get_rocm_path", return_value=None):
            result = detector.quick_check()
            assert result is False


class TestConfigGenerator:
    """Test ConfigGenerator class."""

    def test_mi300x_config(self):
        gen = ConfigGenerator(gpu_model="MI300X")
        config = gen.generate_pytorch_config(
            precision=PrecisionType.BF16,
            num_gpus=1,
        )
        assert isinstance(config, PyTorchConfig)
        assert "HSA_OVERRIDE_GFX_VERSION" in config.env_vars
        assert config.env_vars["HSA_OVERRIDE_GFX_VERSION"] == "11.0.0"
        assert config.allow_tf32 is True

    def test_multi_gpu_config(self):
        gen = ConfigGenerator(gpu_model="MI300X")
        config = gen.generate_pytorch_config(num_gpus=4)
        assert "0,1,2,3" in config.env_vars.get("HIP_VISIBLE_DEVICES", "")

    def test_rocm_config(self):
        gen = ConfigGenerator(gpu_model="MI300X")
        config = gen.generate_rocm_config(num_gpus=4)
        assert isinstance(config, ROCmConfig)
        assert config.hsa_override_gfx_version == "11.0.0"

    def test_launch_config(self):
        gen = ConfigGenerator(gpu_model="MI300X")
        config = gen.generate_launch_config(num_gpus=8)
        assert isinstance(config, LaunchConfig)
        assert config.nproc_per_node == 8

    def test_docker_env(self):
        gen = ConfigGenerator(gpu_model="MI300X")
        env = gen.generate_docker_env(num_gpus=2)
        assert "HIP_VISIBLE_DEVICES" in env
        assert "MI300X" in env

    def test_generate_env_export(self):
        gen = ConfigGenerator(gpu_model="MI300X")
        config = gen.generate_pytorch_config()
        export = config.generate_env_export()
        assert "#!/bin/bash" in export
        assert "export" in export

    def test_generate_config_convenience(self):
        from amd_instinct_toolkit.config_gen import generate_config
        config = generate_config(
            gpu_model="MI300X",
            workload="inference",
            precision="bf16",
            num_gpus=1,
        )
        assert isinstance(config, PyTorchConfig)


class TestMemoryProfiler:
    """Test MemoryProfiler class."""

    def test_snapshot_properties(self):
        snapshot = MemorySnapshot(
            total_mb=196608,
            used_mb=98304,
            free_mb=98304,
        )
        assert snapshot.total_gb == 192.0
        assert snapshot.used_gb == 96.0
        assert snapshot.free_gb == 96.0
        assert snapshot.usage_pct == 50.0

    def test_estimate_model_memory_training(self):
        profiler = MemoryProfiler()
        estimates = profiler.estimate_model_memory(
            num_params=7_000_000_000,
            precision="bf16",
            batch_size=1,
            training=True,
        )
        assert "model_params_gb" in estimates
        assert "optimizer_state_gb" in estimates
        assert "gradient_gb" in estimates
        assert "activations_gb" in estimates
        assert "total_with_overhead_gb" in estimates
        assert estimates["model_params_gb"] > 0

    def test_estimate_model_memory_inference(self):
        profiler = MemoryProfiler()
        estimates = profiler.estimate_model_memory(
            num_params=7_000_000_000,
            precision="bf16",
            batch_size=1,
            training=False,
        )
        assert "kv_cache_gb" in estimates
        assert "total_with_overhead_gb" in estimates

    def test_estimate_model_memory_convenience(self):
        estimates = estimate_model_memory("llama-70b", training=True)
        assert estimates["model_params_gb"] > 50

    def test_estimate_unknown_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            estimate_model_memory("nonexistent-model-999")

    def test_memory_profile_summary(self):
        from amd_instinct_toolkit.memory_profiler import MemoryProfile
        profile = MemoryProfile(
            snapshots=[MemorySnapshot(used_mb=100000)],
            peak_used_mb=150000,
            avg_used_mb=120000,
        )
        summary = profile.summary()
        assert "Peak" in summary


class TestBenchmarkRunner:
    """Test BenchmarkRunner class."""

    def test_init(self):
        runner = BenchmarkRunner(gpu_model="MI300X")
        assert runner.gpu_model == "MI300X"
        assert runner.warmup_iterations == 5
        assert runner.benchmark_iterations == 20

    def test_benchmark_result_properties(self):
        result = BenchmarkResult(
            name="test",
            category="matmul",
            tokens_per_second=100.0,
            time_per_iter_ms=5.0,
        )
        assert "100.0 tok/s" in result.throughput_str
        assert "5.00 ms" in result.latency_str

    def test_benchmark_suite(self):
        suite = BenchmarkSuite(name="Test Suite")
        result = BenchmarkResult(name="test", category="matmul")
        suite.add_result(result)
        assert len(suite.results) == 1

    def test_benchmark_suite_summary(self):
        suite = BenchmarkSuite(
            name="Test Suite",
            start_time=0,
            end_time=10,
        )
        suite.add_result(BenchmarkResult(
            name="matmul_4096x4096",
            category="matmul",
            gpu_model="MI300X",
            precision="bf16",
            batch_size=1,
            tokens_per_second=1000,
            time_per_iter_ms=5.0,
            peak_memory_mb=1024,
        ))
        summary = suite.summary()
        assert "Test Suite" in summary
        assert "matmul_4096x4096" in summary

    def test_benchmark_suite_markdown(self):
        suite = BenchmarkSuite(name="Test")
        suite.add_result(BenchmarkResult(name="test", category="matmul"))
        md = suite.to_markdown()
        assert "| Benchmark |" in md

    def test_sample_results(self):
        from amd_instinct_toolkit.benchmark import SAMPLE_MI300X_RESULTS
        assert len(SAMPLE_MI300X_RESULTS) > 0
        assert all("model" in r for r in SAMPLE_MI300X_RESULTS)


class TestServingOptimizer:
    """Test ServingOptimizer class."""

    def test_vllm_config(self):
        optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=1)
        config = optimizer.generate_vllm_config(model="meta-llama/Llama-2-7b-hf")
        assert isinstance(config, VLLMConfig)
        assert config.model == "meta-llama/Llama-2-7b-hf"
        assert config.dtype == "bfloat16"
        assert config.tensor_parallel_size == 1

    def test_vllm_config_multi_gpu(self):
        optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=8)
        config = optimizer.generate_vllm_config(
            model="meta-llama/Llama-2-70b-hf",
            max_model_len=4096,
        )
        assert config.tensor_parallel_size == 8

    def test_vllm_cli_args(self):
        config = VLLMConfig(model="test-model")
        args = config.to_cli_args()
        assert any("--model=" in a for a in args)

    def test_vllm_command(self):
        config = VLLMConfig(model="test-model")
        cmd = config.to_command()
        assert "python -m vllm" in cmd
        assert "test-model" in cmd

    def test_sglang_config(self):
        optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=1)
        config = optimizer.generate_sglang_config(model="meta-llama/Llama-2-7b-hf")
        assert isinstance(config, SGLangConfig)
        assert config.model_path == "meta-llama/Llama-2-7b-hf"
        assert config.dtype == "bfloat16"

    def test_sglang_command(self):
        config = SGLangConfig(model_path="test-model")
        cmd = config.to_command()
        assert "sglang" in cmd
        assert "test-model" in cmd

    def test_generate_serving_config_vllm(self):
        config = generate_serving_config(
            model="test-model",
            gpu_model="MI300X",
            framework="vllm",
        )
        assert isinstance(config, VLLMConfig)

    def test_generate_serving_config_sglang(self):
        config = generate_serving_config(
            model="test-model",
            gpu_model="MI300X",
            framework="sglang",
        )
        assert isinstance(config, SGLangConfig)

    def test_generate_serving_config_invalid(self):
        with pytest.raises(ValueError, match="Unknown framework"):
            generate_serving_config(model="test", framework="invalid")

    def test_recommendations(self):
        optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=1)
        recs = optimizer.get_serving_recommendations(7.0)
        assert "gpu" in recs
        assert "configs" in recs
        assert "max_batch_size" in recs

    def test_benchmark_script_generation(self):
        optimizer = ServingOptimizer(gpu_model="MI300X", num_gpus=1)
        script = optimizer.generate_benchmark_script("test-model")
        assert "#!/bin/bash" in script
        assert "vllm" in script

    def test_nginx_config(self):
        optimizer = ServingOptimizer(gpu_model="MI300X")
        config = optimizer.generate_nginx_config()
        assert "upstream" in config
        assert "proxy_pass" in config


class TestMultiGPUConfigurator:
    """Test MultiGPUConfigurator class."""

    def test_init(self):
        config = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        assert config.gpu_model == "MI300X"
        assert config.num_gpus == 8

    def test_recommend_strategy(self):
        config = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        # Small model should use DDP
        strategy = config.recommend_strategy(model_params_b=1.0)
        assert strategy == DistributedStrategy.DDP

    def test_generate_config(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        config = configurator.generate_config(
            model_name="meta-llama/Llama-2-70b-hf",
            model_params_b=70.0,
        )
        assert isinstance(config, TrainingConfig)
        assert config.num_gpus == 8
        assert config.model_name == "meta-llama/Llama-2-70b-hf"

    def test_deepspeed_config(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        config = configurator.generate_config(
            strategy=DistributedStrategy.DEEPSPEED_Z3,
            model_params_b=70.0,
        )
        ds_config = configurator.generate_deepspeed_config(config)
        assert "zero_optimization" in ds_config
        assert ds_config["zero_optimization"]["stage"] == 3

    def test_fsdp_config(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        config = configurator.generate_config(
            strategy=DistributedStrategy.FSDP,
            model_params_b=70.0,
        )
        fsdp_config = configurator.generate_fsdp_config(config)
        assert "fsdp_config" in fsdp_config

    def test_accelerate_config(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        config = configurator.generate_config(
            strategy=DistributedStrategy.FSDP,
            model_params_b=70.0,
        )
        accel_config = configurator.generate_accelerate_config(config)
        assert "distributed_type" in accel_config

    def test_training_config_properties(self):
        config = TrainingConfig(
            num_gpus=8,
            batch_size_per_gpu=4,
            gradient_accumulation_steps=2,
        )
        assert config.total_batch_size == 64
        assert config.world_size == 8

    def test_estimate_training_time(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        result = configurator.estimate_training_time(
            model_params_b=7.0,
            dataset_size=10000,
            batch_size_per_gpu=4,
        )
        assert "estimated_time_hours" in result
        assert result["num_gpus"] == 8

    def test_get_recommended_batch_size(self):
        recs = get_recommended_batch_size(
            model_params_b=7.0,
            gpu_model="MI300X",
            num_gpus=8,
        )
        assert "max_batch_per_gpu" in recs
        assert recs["max_batch_per_gpu"] > 0

    def test_env_file(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        config = configurator.generate_config()
        env = configurator.generate_env_file(config)
        assert "HIP_VISIBLE_DEVICES" in env
        assert "MASTER_ADDR" in env

    def test_torchrun_command(self):
        configurator = MultiGPUConfigurator(gpu_model="MI300X", num_gpus=8)
        config = configurator.generate_config()
        cmd = configurator.generate_torchrun_command(config, "train.py")
        assert "torchrun" in cmd
        assert "train.py" in cmd


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
