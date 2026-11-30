import json
import os
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpu_backends import (
    BaseGpuBackend,
    GpuSnapshot,
    MultiGpuMonitor,
    RocmGpuBackend,
    integrate_energy_j,
    parse_gpu_indices,
    parse_rocm_smi_json,
)
from sce_multi_gpu import run_parallel_measurement, write_multi_gpu_archive


class FakeMultiGpuBackend(BaseGpuBackend):
    vendor = "nvidia"

    def __init__(self):
        self._tick = {0: 0, 1: 0}

    def device_count(self) -> int:
        return 2

    def snapshot(self, gpu_index: int) -> GpuSnapshot:
        t = self._tick[gpu_index]
        self._tick[gpu_index] += 1
        # Simulated 200 W card (GPU 0) and 250 W card (GPU 1) sampled at 1.0 s virtual intervals
        power = 200.0 if gpu_index == 0 else 250.0
        return GpuSnapshot(
            timestamp_s=float(t),
            gpu_index=gpu_index,
            vendor="nvidia",
            name=f"NVIDIA H100 #{gpu_index}",
            power_w=power,
            energy_counter_j=power * float(t),
            util_gpu_pct=92.0,
            mem_used_mib=42000.0,
            mem_total_mib=81920.0,
            temp_c=64.0,
            throttled=False,
            uuid_hash=f"fake{gpu_index}",
        )


class MultiGpuTests(unittest.TestCase):
    def test_parse_gpu_indices(self):
        self.assertEqual(parse_gpu_indices("0,1,2,3"), [0, 1, 2, 3])
        self.assertEqual(parse_gpu_indices(""), [0])
        with self.assertRaises(ValueError):
            parse_gpu_indices("0,0")
        with self.assertRaises(ValueError):
            parse_gpu_indices("0,abc")

    def test_rocm_smi_json_parsing_and_trapezoidal_energy(self):
        sample = json.dumps({
            "card0": {
                "Card series": "AMD Instinct MI300X",
                "Average Graphics Package Power (W)": "420.5",
                "GPU use (%)": "88",
                "VRAM Total Used Memory (B)": str(64 * 1024 * 1024 * 1024),
                "VRAM Total Memory (B)": str(192 * 1024 * 1024 * 1024),
                "Temperature (Sensor edge) (C)": "62.0",
                "Unique ID": "0x1234abcd",
            },
            "card1": {
                "Card series": "AMD Instinct MI300X",
                "Average Graphics Package Power (W)": "430.0",
                "GPU use (%)": "90",
                "VRAM Total Used Memory (B)": str(65 * 1024 * 1024 * 1024),
                "VRAM Total Memory (B)": str(192 * 1024 * 1024 * 1024),
                "Temperature (Sensor edge) (C)": "63.0",
                "Unique ID": "0x5678ef01",
            },
        })
        backend = RocmGpuBackend(runner=lambda _cmd: sample)
        self.assertEqual(backend.device_count(), 2)
        s0 = parse_rocm_smi_json(sample, 0, now_s=0.0)
        s1 = parse_rocm_smi_json(sample, 0, now_s=2.0)
        self.assertEqual(s0.vendor, "amd-rocm")
        self.assertIn("MI300X", s0.name)
        energy = integrate_energy_j([s0, s1])
        self.assertEqual(energy["energy_source"], "sampled_power_trapezoid")
        self.assertAlmostEqual(energy["energy_j"], 841.0, places=3)

    def test_parallel_multi_gpu_measurement_and_archive(self):
        backend = FakeMultiGpuBackend()
        monitor = MultiGpuMonitor(backend=backend, gpu_indices=[0, 1], interval_s=0.01)

        def fake_worker(_gpu_idx: int):
            return {"output_tokens": 512}

        summary = run_parallel_measurement([0, 1], fake_worker, monitor, repeats=3, warmup=1)
        self.assertEqual(summary["gpu_count"], 2)
        self.assertEqual(summary["gpu_indices"], [0, 1])
        self.assertEqual(summary["total_output_tokens"], 3 * 2 * 512)
        self.assertGreater(summary["total_energy_j"], 0)
        self.assertGreater(summary["j_per_output_token"], 0)
        self.assertEqual(len(summary["per_gpu_energy"]), 2)

        with tempfile.TemporaryDirectory() as tmp:
            out_zip = os.path.join(tmp, "multi.zip")
            write_multi_gpu_archive(out_zip, summary, monitor)
            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertEqual(names, {"metrics.json", "telemetry_multi.csv", "SHA256SUMS"})
                metrics = json.loads(zf.read("metrics.json"))
                self.assertEqual(metrics["gpu_count"], 2)


if __name__ == "__main__":
    unittest.main()
