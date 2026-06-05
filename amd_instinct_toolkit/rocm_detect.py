"""
ROCm environment detection and health checks.

Detects ROCm version, GPU information, driver status, and provides
health check diagnostics for AMD Instinct GPUs.
"""

import os
import re
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field, asdict

from .utils import (
    run_command,
    get_rocm_path,
    AMD_GPU_ARCHITECTURES,
    check_torch_rocm,
    get_system_info,
)

logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    """Information about a single AMD GPU."""

    index: int
    name: str
    uuid: str = ""
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    temperature_c: float = 0.0
    power_w: float = 0.0
    power_limit_w: float = 0.0
    utilization_pct: float = 0.0
    memory_clock_mhz: float = 0.0
    engine_clock_mhz: float = 0.0
    pcie_gen: int = 0
    pcie_width: int = 0
    driver_version: str = ""
    vbios_version: str = ""
    serial: str = ""
    unique_id: str = ""
    numa_node: int = -1
    architecture: str = ""
    compute_units: int = 0

    @property
    def vram_total_gb(self) -> float:
        return round(self.vram_total_mb / 1024, 1)

    @property
    def vram_used_gb(self) -> float:
        return round(self.vram_used_mb / 1024, 1)

    @property
    def vram_usage_pct(self) -> float:
        if self.vram_total_mb == 0:
            return 0.0
        return round((self.vram_used_mb / self.vram_total_mb) * 100, 1)

    @property
    def is_mi300x(self) -> bool:
        return "MI300X" in self.name.upper() or "MI300" in self.name.upper()

    @property
    def known_specs(self) -> Optional[Dict[str, Any]]:
        """Look up known specs for this GPU model."""
        for model, specs in AMD_GPU_ARCHITECTURES.items():
            if model.lower() in self.name.lower():
                return specs
        return None

    def summary(self) -> str:
        """Return a human-readable summary."""
        lines = [
            f"GPU {self.index}: {self.name}",
            f"  VRAM: {self.vram_used_gb:.1f} / {self.vram_total_gb:.1f} GB ({self.vram_usage_pct:.1f}%)",
        ]
        if self.temperature_c > 0:
            lines.append(f"  Temp: {self.temperature_c:.0f}°C")
        if self.power_w > 0:
            lines.append(f"  Power: {self.power_w:.0f}W / {self.power_limit_w:.0f}W")
        if self.utilization_pct > 0:
            lines.append(f"  Utilization: {self.utilization_pct:.1f}%")
        if self.architecture:
            lines.append(f"  Arch: {self.architecture}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ROCmInfo:
    """ROCm installation information."""

    version: str = ""
    rocm_path: str = ""
    driver_version: str = ""
    kernel_version: str = ""
    hip_version: str = ""
    is_installed: bool = False
    gpus: List[GPUInfo] = field(default_factory=list)
    system_info: Dict[str, Any] = field(default_factory=dict)
    torch_rocm_version: Optional[str] = None
    torch_has_rocm: bool = False
    environment_issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)

    @property
    def gpu_count(self) -> int:
        return len(self.gpus)

    @property
    def total_vram_gb(self) -> float:
        return sum(g.vram_total_gb for g in self.gpus)

    @property
    def has_mi300x(self) -> bool:
        return any(g.is_mi300x for g in self.gpus)

    @property
    def is_healthy(self) -> bool:
        return len(self.environment_issues) == 0

    def summary(self) -> str:
        """Return a comprehensive summary."""
        lines = [
            "=" * 60,
            "  AMD ROCm Environment Report",
            "=" * 60,
            "",
            f"  ROCm Installed: {'✅ Yes' if self.is_installed else '❌ No'}",
        ]

        if self.is_installed:
            lines.extend([
                f"  ROCm Version:   {self.version}",
                f"  ROCm Path:      {self.rocm_path}",
                f"  Driver Version: {self.driver_version}",
                f"  HIP Version:    {self.hip_version}",
            ])

        lines.extend([
            "",
            f"  PyTorch ROCm:   {'✅ ' + self.torch_rocm_version if self.torch_has_rocm else '❌ Not available'}",
            "",
            f"  GPU Count:      {self.gpu_count}",
            f"  Total VRAM:     {self.total_vram_gb:.1f} GB",
            f"  MI300X Present: {'✅ Yes' if self.has_mi300x else '❌ No'}",
            "",
        ])

        if self.gpus:
            lines.append("  GPUs:")
            for gpu in self.gpus:
                lines.append(f"    [{gpu.index}] {gpu.name} - {gpu.vram_total_gb:.1f} GB")
                if gpu.temperature_c > 0:
                    lines.append(f"        Temp: {gpu.temperature_c:.0f}°C | Power: {gpu.power_w:.0f}W | Util: {gpu.utilization_pct:.0f}%")
            lines.append("")

        if self.environment_issues:
            lines.append("  ⚠️  Issues:")
            for issue in self.environment_issues:
                lines.append(f"    • {issue}")
            lines.append("")

        if self.recommendations:
            lines.append("  💡 Recommendations:")
            for rec in self.recommendations:
                lines.append(f"    • {rec}")
            lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["gpus"] = [g.to_dict() for g in self.gpus]
        return d

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class ROCmDetector:
    """Detect and validate ROCm environment for AMD Instinct GPUs."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._info: Optional[ROCmInfo] = None

    def detect(self) -> ROCmInfo:
        """Run full detection and return ROCmInfo."""
        logger.info("Starting ROCm environment detection...")

        info = ROCmInfo()
        info.system_info = get_system_info()

        # Check ROCm installation
        self._detect_rocm_installation(info)

        # Check PyTorch ROCm support
        self._detect_torch_rocm(info)

        # Detect GPUs
        self._detect_gpus(info)

        # Run health checks
        self._run_health_checks(info)

        # Generate recommendations
        self._generate_recommendations(info)

        self._info = info
        logger.info(f"Detection complete: {info.gpu_count} GPU(s) found")
        return info

    def _detect_rocm_installation(self, info: ROCmInfo) -> None:
        """Detect ROCm installation details."""
        rocm_path = get_rocm_path()
        if rocm_path:
            info.is_installed = True
            info.rocm_path = str(rocm_path)

            # Try to get version from version file
            version_file = rocm_path / ".info" / "version"
            if not version_file.exists():
                version_file = rocm_path / "share" / "rocm" / ".info" / "version"
            if version_file.exists():
                try:
                    info.version = version_file.read_text().strip()
                except Exception:
                    pass

            # Fallback: rocm-smi version
            if not info.version:
                rc, stdout, _ = run_command(["rocm-smi", "--version"])
                if rc == 0:
                    for line in stdout.split("\n"):
                        if "rocm-smi" in line.lower() or "version" in line.lower():
                            match = re.search(r"(\d+\.\d+[\.\d]*)", line)
                            if match:
                                info.version = match.group(1)
                                break

            # Get HIP version
            rc, stdout, _ = run_command(["hipconfig", "--version"])
            if rc == 0:
                info.hip_version = stdout.strip()

            # Get driver version
            rc, stdout, _ = run_command(["cat", "/sys/module/amdgpu/version"])
            if rc == 0:
                info.driver_version = stdout.strip()

            # Kernel version
            rc, stdout, _ = run_command(["uname", "-r"])
            if rc == 0:
                info.kernel_version = stdout.strip()
        else:
            info.is_installed = False

    def _detect_torch_rocm(self, info: ROCmInfo) -> None:
        """Detect PyTorch ROCm support."""
        has_rocm, version = check_torch_rocm()
        info.torch_has_rocm = has_rocm
        info.torch_rocm_version = version

    def _detect_gpus(self, info: ROCmInfo) -> None:
        """Detect AMD GPUs using multiple methods."""
        gpus: List[GPUInfo] = []

        # Method 1: PyTorch (most reliable if available)
        try:
            import torch

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    gpu = GPUInfo(
                        index=i,
                        name=props.name if hasattr(props, "name") else str(props),
                        vram_total_mb=props.total_mem // (1024 * 1024) if hasattr(props, "total_mem") else 0,
                    )
                    gpus.append(gpus)
        except (ImportError, Exception) as e:
            logger.debug(f"PyTorch GPU detection failed: {e}")

        # Method 2: rocm-smi (fallback)
        if not gpus:
            gpus = self._detect_gpus_rocm_smi()

        # Method 3: /sys filesystem
        if not gpus:
            gpus = self._detect_gpus_sysfs()

        info.gpus = gpus

    def _detect_gpus_rocm_smi(self) -> List[GPUInfo]:
        """Detect GPUs using rocm-smi."""
        gpus: List[GPUInfo] = []

        # Get basic info
        rc, stdout, _ = run_command(
            ["rocm-smi", "--showproductname", "--showmeminfo", "vram",
             "--showtemp", "--showpower", "--showuse", "--showclocks",
             "--showpcie", "--json"]
        )

        if rc != 0:
            # Try simpler command
            rc, stdout, _ = run_command(["rocm-smi", "--showid"])
            if rc == 0:
                for i, line in enumerate(stdout.split("\n")):
                    line = line.strip()
                    if line and "GPU" in line:
                        gpu = GPUInfo(index=i, name=line)
                        gpus.append(gpu)
            return gpus

        # Parse JSON output if available
        try:
            data = json.loads(stdout)
            for key, value in data.items():
                if key.startswith("card"):
                    idx = int(key.replace("card", ""))
                    gpu = GPUInfo(
                        index=idx,
                        name=value.get("Card series", value.get("Card model", f"AMD GPU {idx}")),
                        temperature_c=float(value.get("Temperature (Sensor edge) (C)", 0)),
                        power_w=float(value.get("Average Graphics Package Power (W)", 0)),
                        power_limit_w=float(value.get("Max Graphics Package Power (W)", 0)),
                    )

                    # Memory info
                    vram_total = value.get("VRAM Total Memory (B)", 0)
                    vram_used = value.get("VRAM Total Used Memory (B)", 0)
                    if vram_total:
                        gpu.vram_total_mb = int(vram_total) // (1024 * 1024)
                    if vram_used:
                        gpu.vram_used_mb = int(vram_used) // (1024 * 1024)

                    gpus.append(gpu)
        except (json.JSONDecodeError, KeyError, ValueError):
            # Parse text output
            pass

        return gpus

    def _detect_gpus_sysfs(self) -> List[GPUInfo]:
        """Detect GPUs from /sys filesystem."""
        gpus: List[GPUInfo] = []
        drm_path = Path("/sys/class/drm")

        if not drm_path.exists():
            return gpus

        idx = 0
        for card_dir in sorted(drm_path.glob("card*")):
            device_dir = card_dir / "device"
            if not device_dir.exists():
                continue

            # Check if it's an AMD GPU
            vendor_file = device_dir / "vendor"
            if vendor_file.exists():
                vendor = vendor_file.read_text().strip()
                if vendor != "0x1002":  # AMD vendor ID
                    continue

            name_file = device_dir / "product_name"
            name = name_file.read_text().strip() if name_file.exists() else f"AMD GPU {idx}"

            gpu = GPUInfo(index=idx, name=name)

            # Try to get VRAM from mem_info
            for subdir in ["mem_info_vram_total", "device/mem_info_vram_total"]:
                vram_file = device_dir / subdir
                if vram_file.exists():
                    try:
                        gpu.vram_total_mb = int(vram_file.read_text().strip()) // (1024 * 1024)
                    except ValueError:
                        pass
                    break

            gpus.append(gpu)
            idx += 1

        return gpus

    def _run_health_checks(self, info: ROCmInfo) -> None:
        """Run health checks and populate issues list."""
        issues = []

        if not info.is_installed:
            issues.append("ROCm is not installed or not found in standard paths")

        if not info.torch_has_rocm:
            issues.append("PyTorch is not built with ROCm support")

        if info.gpu_count == 0:
            issues.append("No AMD GPUs detected")

        for gpu in info.gpus:
            if gpu.temperature_c > 90:
                issues.append(f"GPU {gpu.index} temperature is critical: {gpu.temperature_c}°C")
            if gpu.vram_usage_pct > 95:
                issues.append(f"GPU {gpu.index} VRAM usage is critical: {gpu.vram_usage_pct}%")

        # Check for common environment issues
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible:
            issues.append(
                "CUDA_VISIBLE_DEVICES is set - this may interfere with ROCm. "
                "Use HIP_VISIBLE_DEVICES instead."
            )

        info.environment_issues = issues

    def _generate_recommendations(self, info: ROCmInfo) -> None:
        """Generate optimization recommendations."""
        recs = []

        if info.has_mi300x:
            recs.append(
                "MI300X detected: Enable expandable segments with "
                "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True"
            )
            recs.append(
                "MI300X detected: Set GPU_MAX_HW_QUEUES=8 for optimal performance"
            )
            recs.append(
                "MI300X detected: Disable SDMA with HSA_ENABLE_SDMA=0 for better throughput"
            )

        if info.gpu_count > 1:
            recs.append(
                f"Multi-GPU setup ({info.gpu_count} GPUs): Consider using "
                "FSDP or DeepSpeed for distributed training"
            )

        if not info.torch_has_rocm and info.is_installed:
            recs.append(
                "Install PyTorch with ROCm support: "
                "pip install torch --index-url https://download.pytorch.org/whl/rocm6.0"
            )

        if info.total_vram_gb >= 192:
            recs.append(
                f"With {info.total_vram_gb:.0f}GB total VRAM, you can serve large "
                "LLMs (70B+) with high batch sizes"
            )

        info.recommendations = recs

    def quick_check(self) -> bool:
        """Quick check if ROCm is available and working."""
        rocm_path = get_rocm_path()
        if not rocm_path:
            return False
        rc, _, _ = run_command(["rocm-smi", "--showid"])
        return rc == 0

    def get_gpu_count(self) -> int:
        """Get number of available AMD GPUs."""
        if self._info:
            return self._info.gpu_count

        rc, stdout, _ = run_command(["rocm-smi", "--showid"])
        if rc != 0:
            return 0

        count = 0
        for line in stdout.split("\n"):
            if "GPU" in line and "[" in line:
                count += 1
        return count

    def get_gpu_memory(self, gpu_id: int = 0) -> Tuple[int, int]:
        """Get (used, total) VRAM in MB for a specific GPU."""
        rc, stdout, _ = run_command(
            ["rocm-smi", "-d", str(gpu_id), "--showmeminfo", "vram"]
        )
        if rc != 0:
            return 0, 0

        total = 0
        used = 0
        for line in stdout.split("\n"):
            if "Total" in line and "Memory" in line:
                match = re.search(r"(\d+)", line)
                if match:
                    total = int(match.group(1)) // (1024 * 1024)
            elif "Used" in line and "Memory" in line:
                match = re.search(r"(\d+)", line)
                if match:
                    used = int(match.group(1)) // (1024 * 1024)
        return used, total


def detect_rocm() -> ROCmInfo:
    """Convenience function for quick ROCm detection."""
    detector = ROCmDetector()
    return detector.detect()


def print_rocm_report() -> None:
    """Print a formatted ROCm environment report."""
    info = detect_rocm()
    print(info.summary())
