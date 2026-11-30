import csv
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sce_sweep as sweep


def _write_fake_archive(path: Path, *, schema: str, tps: float, jpt: float, p50: float, throttled: bool = False) -> None:
    if schema == "scetes-multi-gpu/1":
        payload = {
            "schema": "scetes-multi-gpu/1",
            "gpu_vendor": "nvidia",
            "gpu_count": 2,
            "throughput_tokens_s_median": tps,
            "j_per_output_token": jpt,
            "request_latency_p50_s": p50,
            "per_gpu_energy": [{"gpu_index": 0, "throttled": throttled}, {"gpu_index": 1, "throttled": False}],
        }
    else:
        payload = {
            "schema": "sce-infer/1",
            "summary": {
                "throughput_tokens_s_median": tps,
                "j_per_output_token_median": jpt,
                "latency_p50_s": p50,
                "latency_p95_s": p50 * 1.1,
                "throttled": throttled,
            },
        }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("metrics.json", json.dumps(payload))


class SweepTests(unittest.TestCase):
    def test_parsers_validate_inputs(self):
        self.assertEqual(sweep.parse_batch_sizes("1, 8, 32"), [1, 8, 32])
        self.assertEqual(sweep.parse_precisions("FP16, bf16"), ["fp16", "bf16"])
        with self.assertRaises(ValueError):
            sweep.parse_batch_sizes("0,8")
        with self.assertRaises(ValueError):
            sweep.parse_batch_sizes("8,8")
        with self.assertRaises(ValueError):
            sweep.parse_precisions("fp4")

    def test_auto_engine_selects_infer_for_single_nvidia_fp16_and_multi_otherwise(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            p_single = sweep.build_sweep_plan(
                model="Qwen/Qwen2.5-1.5B-Instruct",
                prompt="Test",
                batch_sizes=[1, 8],
                precisions=["fp16"],
                output_tokens=128,
                repeats=5,
                warmup=1,
                gpus=[0],
                vendor="auto",
                mode="data-parallel",
                out_dir=out_dir,
            )
            self.assertEqual([p.engine for p in p_single], ["infer", "infer"])
            self.assertIn("--no-upload", p_single[0].command)

            p_multi = sweep.build_sweep_plan(
                model="Qwen/Qwen2.5-1.5B-Instruct",
                prompt="Test",
                batch_sizes=[8],
                precisions=["fp16", "bf16"],
                output_tokens=128,
                repeats=5,
                warmup=1,
                gpus=[0, 1],
                vendor="nvidia",
                mode="data-parallel",
                out_dir=out_dir,
            )
            self.assertEqual([p.engine for p in p_multi], ["multi", "multi"])
            self.assertIn("--precision", p_multi[1].command)
            self.assertIn("bf16", p_multi[1].command)

    def test_run_sweep_writes_json_csv_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            plan = sweep.build_sweep_plan(
                model="Qwen/Qwen2.5-1.5B-Instruct",
                prompt="Secret prompt never saved",
                batch_sizes=[1, 8, 32],
                precisions=["fp16"],
                output_tokens=128,
                repeats=3,
                warmup=1,
                gpus=[0, 1],
                vendor="nvidia",
                mode="data-parallel",
                out_dir=out_dir,
            )
            fake_data = {
                "run_b1_fp16.zip": (120.0, 2.4, 1.05),
                "run_b8_fp16.zip": (620.0, 0.55, 1.65),
                "run_b32_fp16.zip": (1400.0, 0.28, 2.90),
            }

            def fake_runner(cmd):
                out_path = Path(cmd[cmd.index("--output") + 1])
                tps, jpt, p50 = fake_data[out_path.name]
                _write_fake_archive(out_path, schema="scetes-multi-gpu/1", tps=tps, jpt=jpt, p50=p50)

            summary = sweep.run_sweep(plan, out_dir, runner=fake_runner)
            self.assertEqual(summary["configurations"], 3)
            self.assertEqual(summary["fastest"]["batch_size"], 32)
            self.assertEqual(summary["lowest_energy_per_token"]["batch_size"], 32)
            self.assertNotIn("Secret prompt", (out_dir / "sweep_summary.json").read_text(encoding="utf-8"))

            with (out_dir / "sweep_summary.csv").open("r", encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 3)
            self.assertEqual(csv_rows[2]["batch_size"], "32")

            sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(sums), 5)  # 3 zips + summary json + summary csv


if __name__ == "__main__":
    unittest.main()
