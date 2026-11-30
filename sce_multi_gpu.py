#!/usr/bin/env python3
"""SCETES multi-GPU parallel inference measurement tool.

Measures throughput, batch latency and aggregated GPU energy across multiple NVIDIA or AMD ROCm GPUs
in parallel:
  - `--mode data-parallel`: runs one worker per GPU concurrently with barrier-synchronised timing.
  - `--mode tensor-parallel`: loads one model across `--gpus` via `device_map="auto"` and samples all GPUs.

Example:
  python3 sce_multi_gpu.py --gpus 0,1 --mode data-parallel --model Qwen/Qwen2.5-1.5B-Instruct \
    --prompt "Explain how a refrigerator works." --batch-size 16 --repeats 20 --output run_2gpu.zip

Nothing is sent over the network. Prompts and model outputs are never stored in the archive.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import threading
import time
import zipfile
from typing import Any, Callable, Dict, List, Optional, Sequence

from gpu_backends import MultiGpuMonitor, detect_gpu_backend, parse_gpu_indices

VERSION = "1.1.0"


def run_parallel_measurement(
    gpu_indices: Sequence[int],
    worker_fn: Callable[[int], Dict[str, Any]],
    monitor: MultiGpuMonitor,
    repeats: int = 1,
    warmup: int = 0,
) -> Dict[str, Any]:
    """Execute barrier-synchronised parallel runs across `gpu_indices` while sampling all GPUs simultaneously."""
    indices = list(gpu_indices)
    if not indices:
        raise ValueError("At least one GPU index is required")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    def _run_round() -> Dict[str, Any]:
        barrier = threading.Barrier(len(indices))
        results: Dict[int, Dict[str, Any]] = {}
        errors: List[BaseException] = []

        def _target(gpu_idx: int) -> None:
            try:
                barrier.wait(timeout=60.0)
                t0 = time.perf_counter()
                out = worker_fn(gpu_idx)
                dt = max(1e-9, time.perf_counter() - t0)
                results[gpu_idx] = {
                    "gpu_index": gpu_idx,
                    "output_tokens": int(out.get("output_tokens", 0)),
                    "elapsed_s": dt,
                }
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_target, args=(idx,)) for idx in indices]
        wall_start = time.perf_counter()
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall_s = max(1e-9, time.perf_counter() - wall_start)
        if errors:
            raise errors[0]

        total_tokens = sum(r["output_tokens"] for r in results.values())
        return {
            "wall_s": round(wall_s, 6),
            "total_output_tokens": total_tokens,
            "aggregate_tokens_per_s": round(total_tokens / wall_s, 4),
            "per_gpu_runs": [results[idx] for idx in indices],
        }

    for _ in range(max(0, warmup)):
        _run_round()

    monitor.start()
    rounds: List[Dict[str, Any]] = []
    try:
        for _ in range(repeats):
            rounds.append(_run_round())
    finally:
        energy_summary = monitor.stop()

    total_tokens_all = sum(r["total_output_tokens"] for r in rounds)
    throughputs = [r["aggregate_tokens_per_s"] for r in rounds]
    latencies = [r["wall_s"] for r in rounds]
    total_energy_j = float(energy_summary["total_energy_j"])
    j_per_token = round(total_energy_j / total_tokens_all, 6) if total_tokens_all > 0 else None

    return {
        "schema": "scetes-multi-gpu/1",
        "gpu_vendor": energy_summary["gpu_vendor"],
        "gpu_count": energy_summary["gpu_count"],
        "gpu_indices": energy_summary["gpu_indices"],
        "repeats": repeats,
        "warmup": warmup,
        "total_output_tokens": total_tokens_all,
        "throughput_tokens_s_median": round(statistics.median(throughputs), 4),
        "request_latency_p50_s": round(statistics.median(latencies), 6),
        "total_energy_j": total_energy_j,
        "j_per_output_token": j_per_token,
        "per_gpu_energy": energy_summary["per_gpu"],
        "rounds": rounds,
    }


def write_multi_gpu_archive(output_path: str, summary: Dict[str, Any], monitor: MultiGpuMonitor) -> None:
    """Write metrics.json, telemetry_multi.csv and SHA256SUMS to a ZIP archive (no prompts/outputs)."""
    metrics_bytes = json.dumps(summary, indent=2, sort_keys=True).encode("utf-8")

    csv_buf = io.StringIO()
    writer = csv.writer(csv_buf)
    writer.writerow(["timestamp_s", "gpu_index", "vendor", "name", "power_w", "energy_counter_j", "util_gpu_pct", "mem_used_mib", "temp_c", "throttled"])
    for idx in monitor.gpu_indices:
        for snap in monitor.records.get(idx, []):
            writer.writerow([
                round(snap.timestamp_s, 6), snap.gpu_index, snap.vendor, snap.name,
                snap.power_w, snap.energy_counter_j, snap.util_gpu_pct, snap.mem_used_mib,
                snap.temp_c, int(snap.throttled),
            ])
    telemetry_bytes = csv_buf.getvalue().encode("utf-8")

    files = {
        "metrics.json": metrics_bytes,
        "telemetry_multi.csv": telemetry_bytes,
    }
    sums = "\n".join(f"{hashlib.sha256(data).hexdigest()}  {name}" for name, data in sorted(files.items())) + "\n"
    files["SHA256SUMS"] = sums.encode("utf-8")

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCETES parallel multi-GPU inference measurement (NVIDIA & AMD ROCm)")
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU indices, e.g. 0,1,2,3")
    parser.add_argument("--vendor", default="auto", choices=["auto", "nvidia", "amd"], help="GPU telemetry backend")
    parser.add_argument("--mode", default="data-parallel", choices=["data-parallel", "tensor-parallel"])
    parser.add_argument("--model", required=True, help="Hugging Face model identifier or local path")
    parser.add_argument("--prompt", default="Explain how a refrigerator works.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--precision", default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", required=True, help="Output ZIP archive path")
    args = parser.parse_args(argv)

    gpu_indices = parse_gpu_indices(args.gpus)
    backend = detect_gpu_backend(args.vendor)
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        torch_dtype = dtype_map[args.precision]

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        prompts = [args.prompt] * args.batch_size

        monitor = MultiGpuMonitor(backend=backend, gpu_indices=gpu_indices)
        if args.mode == "tensor-parallel":
            model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch_dtype, device_map="auto")
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            in_len = int(inputs["input_ids"].shape[1])

            def _tp_worker(_gpu_idx: int) -> Dict[str, Any]:
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                torch.cuda.synchronize()
                return {"output_tokens": int((out.shape[1] - in_len) * args.batch_size)}

            summary = run_parallel_measurement([gpu_indices[0]], _tp_worker, monitor, repeats=args.repeats, warmup=args.warmup)
            summary["mode"] = "tensor-parallel"
        else:
            models = {}
            encoded = {}
            for idx in gpu_indices:
                dev = f"cuda:{idx}"
                models[idx] = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch_dtype).to(dev)
                encoded[idx] = tokenizer(prompts, return_tensors="pt", padding=True).to(dev)

            def _dp_worker(gpu_idx: int) -> Dict[str, Any]:
                inp = encoded[gpu_idx]
                in_len = int(inp["input_ids"].shape[1])
                with torch.no_grad():
                    out = models[gpu_idx].generate(**inp, max_new_tokens=args.max_new_tokens, do_sample=False)
                torch.cuda.synchronize(gpu_idx)
                return {"output_tokens": int((out.shape[1] - in_len) * args.batch_size)}

            summary = run_parallel_measurement(gpu_indices, _dp_worker, monitor, repeats=args.repeats, warmup=args.warmup)
            summary["mode"] = "data-parallel"

        summary["precision"] = args.precision
        summary["collector_version"] = VERSION
        write_multi_gpu_archive(args.output, summary, monitor)
        print(json.dumps({k: summary[k] for k in ("gpu_vendor", "gpu_count", "precision", "throughput_tokens_s_median", "total_energy_j", "j_per_output_token")}))
        return 0
    finally:
        backend.close()


if __name__ == "__main__":
    raise SystemExit(main())
