"""Multi-vendor & multi-GPU telemetry backends for the SCETES collector.

Supports:
- NVIDIA GPUs via NVML (`pynvml` / `nvidia-ml-py`): T4, L4, L40S, A10G, A100, H100, H200, RTX series.
- AMD ROCm GPUs via `amd-smi` or `rocm-smi`: Instinct MI250/MI300X, Radeon PRO/RX (trapezoidal power integration).
- Parallel multi-GPU sampling across an arbitrary list of GPU indices (`--gpus 0,1,2,3`).

Nothing is sent over the network. Prompts and model outputs are never recorded.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class GpuSnapshot:
    timestamp_s: float
    gpu_index: int
    vendor: str
    name: str
    power_w: Optional[float]
    energy_counter_j: Optional[float]
    util_gpu_pct: Optional[float]
    mem_used_mib: Optional[float]
    mem_total_mib: Optional[float]
    temp_c: Optional[float]
    throttled: bool = False
    uuid_hash: str = ""


def _hash_id(raw: str) -> str:
    return hashlib.sha256(str(raw).encode("utf-8")).hexdigest()[:16]


def parse_gpu_indices(spec: str) -> List[int]:
    """Parse a comma-separated list of unique non-negative GPU indices (e.g. '0,1,2,3')."""
    if not spec or not str(spec).strip():
        return [0]
    out: List[int] = []
    seen = set()
    for part in str(spec).split(","):
        token = part.strip()
        if not token.isdigit():
            raise ValueError(f"Invalid GPU index: {token!r}")
        idx = int(token)
        if idx in seen:
            raise ValueError(f"Duplicate GPU index: {idx}")
        seen.add(idx)
        out.append(idx)
    return out


class BaseGpuBackend:
    vendor: str = "unknown"

    def device_count(self) -> int:
        raise NotImplementedError

    def snapshot(self, gpu_index: int) -> GpuSnapshot:
        raise NotImplementedError

    def close(self) -> None:
        return None


class NvmlGpuBackend(BaseGpuBackend):
    """NVIDIA NVML backend covering any NVML-capable NVIDIA GPU (single or multi-GPU)."""

    vendor = "nvidia"

    def __init__(self, pynvml_module: Any = None):
        if pynvml_module is None:
            import pynvml as pynvml_module  # type: ignore
        self._nvml = pynvml_module
        self._nvml.nvmlInit()

    def device_count(self) -> int:
        return int(self._nvml.nvmlDeviceGetCount())

    def snapshot(self, gpu_index: int) -> GpuSnapshot:
        now = time.monotonic()
        h = self._nvml.nvmlDeviceGetHandleByIndex(gpu_index)
        raw_name = self._nvml.nvmlDeviceGetName(h)
        name = raw_name.decode("utf-8", "replace") if isinstance(raw_name, bytes) else str(raw_name)
        raw_uuid = self._nvml.nvmlDeviceGetUUID(h)
        uuid = raw_uuid.decode("utf-8", "replace") if isinstance(raw_uuid, bytes) else str(raw_uuid)

        power_w: Optional[float] = None
        try:
            power_w = float(self._nvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
        except Exception:
            pass

        energy_j: Optional[float] = None
        try:
            energy_j = float(self._nvml.nvmlDeviceGetTotalEnergyConsumption(h)) / 1000.0
        except Exception:
            pass

        util_pct: Optional[float] = None
        try:
            util_pct = float(self._nvml.nvmlDeviceGetUtilizationRates(h).gpu)
        except Exception:
            pass

        mem_used: Optional[float] = None
        mem_total: Optional[float] = None
        try:
            mem = self._nvml.nvmlDeviceGetMemoryInfo(h)
            mem_used = float(mem.used) / (1024.0 * 1024.0)
            mem_total = float(mem.total) / (1024.0 * 1024.0)
        except Exception:
            pass

        temp_c: Optional[float] = None
        try:
            temp_c = float(self._nvml.nvmlDeviceGetTemperature(h, 0))
        except Exception:
            pass

        throttled = False
        try:
            reasons = int(self._nvml.nvmlDeviceGetCurrentClocksThrottleReasons(h))
            # Ignore idle (0x1) and applications-clocks-setting (0x2); flag power/thermal/sync throttling.
            throttled = bool(reasons & ~0x3)
        except Exception:
            pass

        return GpuSnapshot(
            timestamp_s=now,
            gpu_index=gpu_index,
            vendor=self.vendor,
            name=name,
            power_w=power_w,
            energy_counter_j=energy_j,
            util_gpu_pct=util_pct,
            mem_used_mib=mem_used,
            mem_total_mib=mem_total,
            temp_c=temp_c,
            throttled=throttled,
            uuid_hash=_hash_id(uuid),
        )

    def close(self) -> None:
        try:
            self._nvml.nvmlShutdown()
        except Exception:
            pass


def parse_rocm_smi_json(raw_json: str, gpu_index: int, now_s: Optional[float] = None) -> GpuSnapshot:
    """Parse `rocm-smi --showpower --showuse --showmeminfo vram --showtemp --showproductname --json`."""
    data = json.loads(raw_json)
    card_key = f"card{gpu_index}"
    if card_key not in data:
        # Fallback: pick by sorted card index
        cards = sorted(k for k in data.keys() if k.startswith("card"))
        if gpu_index >= len(cards):
            raise IndexError(f"ROCm GPU index {gpu_index} not found")
        card_key = cards[gpu_index]
    card = data[card_key]

    def _num(*keys: str) -> Optional[float]:
        for k in keys:
            val = card.get(k)
            if val is not None and str(val).strip() not in ("", "N/A"):
                cleaned = "".join(ch for ch in str(val) if ch.isdigit() or ch in ".-")
                if cleaned:
                    return float(cleaned)
        return None

    name = str(card.get("Card series") or card.get("Card model") or f"AMD ROCm GPU {gpu_index}")
    power_w = _num("Average Graphics Package Power (W)", "Current Socket Graphics Package Power (W)", "Power (W)")
    util_pct = _num("GPU use (%)")
    vram_used_b = _num("VRAM Total Used Memory (B)")
    vram_total_b = _num("VRAM Total Memory (B)")
    temp_c = _num("Temperature (Sensor edge) (C)", "Temperature (Sensor junction) (C)")
    uid = str(card.get("Unique ID") or card_key)

    return GpuSnapshot(
        timestamp_s=time.monotonic() if now_s is None else now_s,
        gpu_index=gpu_index,
        vendor="amd-rocm",
        name=name,
        power_w=power_w,
        energy_counter_j=None,
        util_gpu_pct=util_pct,
        mem_used_mib=(vram_used_b / (1024.0 * 1024.0)) if vram_used_b is not None else None,
        mem_total_mib=(vram_total_b / (1024.0 * 1024.0)) if vram_total_b is not None else None,
        temp_c=temp_c,
        throttled=False,
        uuid_hash=_hash_id(uid),
    )


class RocmGpuBackend(BaseGpuBackend):
    """AMD ROCm GPU telemetry backend using `rocm-smi --json`."""

    vendor = "amd-rocm"

    def __init__(self, runner: Optional[Callable[[List[str]], str]] = None):
        self._runner = runner or self._default_run

    @staticmethod
    def _default_run(cmd: List[str]) -> str:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=5)
        return proc.stdout

    def _query(self) -> str:
        return self._runner([
            "rocm-smi",
            "--showpower",
            "--showuse",
            "--showmeminfo",
            "vram",
            "--showtemp",
            "--showproductname",
            "--showuniqueid",
            "--json",
        ])

    def device_count(self) -> int:
        data = json.loads(self._query())
        return sum(1 for k in data.keys() if k.startswith("card"))

    def snapshot(self, gpu_index: int) -> GpuSnapshot:
        return parse_rocm_smi_json(self._query(), gpu_index)


def detect_gpu_backend(vendor: str = "auto") -> BaseGpuBackend:
    """Select an available GPU telemetry backend (`auto`, `nvidia`, `amd`)."""
    choice = (vendor or "auto").strip().lower()
    if choice in ("auto", "nvidia"):
        try:
            return NvmlGpuBackend()
        except Exception:
            if choice == "nvidia":
                raise
    if choice in ("auto", "amd", "rocm", "amd-rocm"):
        if shutil.which("rocm-smi"):
            return RocmGpuBackend()
        if choice != "auto":
            raise RuntimeError("rocm-smi was not found on PATH")
    raise RuntimeError("No supported GPU telemetry backend found (NVIDIA NVML or AMD rocm-smi required)")


def integrate_energy_j(snapshots: Sequence[GpuSnapshot]) -> Dict[str, Any]:
    """Compute energy (J) for one GPU from hardware counter delta (preferred) and trapezoidal power integration."""
    if len(snapshots) < 2:
        return {
            "energy_j": 0.0,
            "energy_source": "insufficient_samples",
            "counter_energy_j": None,
            "sampled_energy_j": 0.0,
            "avg_power_w": snapshots[0].power_w if snapshots else None,
            "peak_mem_mib": max((s.mem_used_mib for s in snapshots if s.mem_used_mib is not None), default=None),
            "mean_util_pct": snapshots[0].util_gpu_pct if snapshots else None,
            "throttled_samples": sum(1 for s in snapshots if s.throttled),
            "samples": len(snapshots),
        }

    ordered = sorted(snapshots, key=lambda s: s.timestamp_s)
    sampled_j = 0.0
    powers: List[float] = []
    for prev, cur in zip(ordered, ordered[1:]):
        dt = max(0.0, cur.timestamp_s - prev.timestamp_s)
        if prev.power_w is not None and cur.power_w is not None:
            sampled_j += 0.5 * (prev.power_w + cur.power_w) * dt
            powers.append(cur.power_w)
    if ordered[0].power_w is not None:
        powers.insert(0, ordered[0].power_w)

    counter_j: Optional[float] = None
    first_c = ordered[0].energy_counter_j
    last_c = ordered[-1].energy_counter_j
    if first_c is not None and last_c is not None and last_c >= first_c:
        counter_j = last_c - first_c

    energy_j = counter_j if (counter_j is not None and counter_j > 0) else sampled_j
    source = "nvml_counter" if (counter_j is not None and counter_j > 0) else "sampled_power_trapezoid"
    utils = [s.util_gpu_pct for s in ordered if s.util_gpu_pct is not None]

    return {
        "gpu_index": ordered[0].gpu_index,
        "vendor": ordered[0].vendor,
        "name": ordered[0].name,
        "energy_j": round(energy_j, 6),
        "energy_source": source,
        "counter_energy_j": round(counter_j, 6) if counter_j is not None else None,
        "sampled_energy_j": round(sampled_j, 6),
        "avg_power_w": round(sum(powers) / len(powers), 3) if powers else None,
        "peak_mem_mib": round(max((s.mem_used_mib for s in ordered if s.mem_used_mib is not None), default=0.0), 2),
        "mean_util_pct": round(sum(utils) / len(utils), 2) if utils else None,
        "throttled_samples": sum(1 for s in ordered if s.throttled),
        "samples": len(ordered),
    }


@dataclass
class MultiGpuMonitor:
    """Samples multiple GPUs in parallel on a background thread and aggregates energy across all devices."""

    backend: BaseGpuBackend
    gpu_indices: List[int]
    interval_s: float = 0.05
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: Optional[threading.Thread] = field(default=None, init=False)
    records: Dict[int, List[GpuSnapshot]] = field(default_factory=dict, init=False)

    def start(self) -> None:
        self.records = {idx: [] for idx in self.gpu_indices}
        self._stop.clear()
        self._capture_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _capture_once(self) -> None:
        for idx in self.gpu_indices:
            self.records[idx].append(self.backend.snapshot(idx))

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._capture_once()

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._capture_once()
        per_gpu = [integrate_energy_j(self.records[idx]) for idx in self.gpu_indices]
        total_energy_j = round(sum(item["energy_j"] for item in per_gpu), 6)
        return {
            "gpu_vendor": self.backend.vendor,
            "gpu_count": len(self.gpu_indices),
            "gpu_indices": list(self.gpu_indices),
            "total_energy_j": total_energy_j,
            "per_gpu": per_gpu,
        }
