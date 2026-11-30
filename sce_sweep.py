#!/usr/bin/env python3
"""SCETES batch-size & precision configuration sweep runner (1.1.0).

Runs a deterministic matrix of batch sizes and precisions locally using `sce_infer.py`
(single NVIDIA GPU, FP16) or `sce_multi_gpu.py` (multi-GPU NVIDIA / AMD ROCm / BF16 / FP32),
collects the measured throughput, latency and GPU energy per output token from each archive,
and writes `sweep_summary.json`, `sweep_summary.csv` and `SHA256SUMS`.

Nothing is sent over the network. Prompts and model outputs are never stored.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from gpu_backends import parse_gpu_indices

VERSION = "1.1.0"
ALLOWED_PRECISIONS = ("fp16", "bf16", "fp32")


@dataclass(frozen=True)
class SweepPoint:
    batch_size: int
    precision: str
    engine: str
    archive_name: str
    command: List[str]


def parse_batch_sizes(spec: str) -> List[int]:
    """Parse a comma-separated list of unique positive batch sizes (e.g. '1,8,32')."""
    if not spec or not str(spec).strip():
        raise ValueError("At least one batch size is required")
    out: List[int] = []
    seen = set()
    for raw in str(spec).split(","):
        tok = raw.strip()
        if not tok.isdigit() or int(tok) <= 0:
            raise ValueError(f"Invalid batch size: {tok!r}")
        val = int(tok)
        if val in seen:
            raise ValueError(f"Duplicate batch size: {val}")
        seen.add(val)
        out.append(val)
    return out


def parse_precisions(spec: str) -> List[str]:
    """Parse a comma-separated list of unique supported precisions (fp16, bf16, fp32)."""
    if not spec or not str(spec).strip():
        return ["fp16"]
    out: List[str] = []
    seen = set()
    for raw in str(spec).split(","):
        tok = raw.strip().lower()
        if tok not in ALLOWED_PRECISIONS:
            raise ValueError(f"Unsupported precision {tok!r}; allowed: {', '.join(ALLOWED_PRECISIONS)}")
        if tok in seen:
            raise ValueError(f"Duplicate precision: {tok}")
        seen.add(tok)
        out.append(tok)
    return out


def build_sweep_plan(
    *,
    model: str,
    prompt: str,
    batch_sizes: Sequence[int],
    precisions: Sequence[str],
    output_tokens: int,
    repeats: int,
    warmup: int,
    gpus: Sequence[int],
    vendor: str,
    mode: str,
    out_dir: Path,
    engine: str = "auto",
    python_exe: str = sys.executable,
    script_dir: Optional[Path] = None,
) -> List[SweepPoint]:
    """Construct the exact list of local collector commands for the sweep matrix."""
    root = script_dir or Path(__file__).resolve().parent
    plan: List[SweepPoint] = []
    for prec in precisions:
        for bs in batch_sizes:
            chosen = engine
            if chosen == "auto":
                use_infer = len(gpus) == 1 and prec == "fp16" and vendor in ("auto", "nvidia")
                chosen = "infer" if use_infer else "multi"
            archive_name = f"run_b{bs}_{prec}.zip"
            archive_path = str(out_dir / archive_name)
            if chosen == "infer":
                if len(gpus) != 1 or prec != "fp16" or vendor == "amd":
                    raise ValueError("engine='infer' only supports 1 NVIDIA GPU with fp16; use engine='multi' or 'auto'")
                cmd = [
                    python_exe,
                    str(root / "sce_infer.py"),
                    "--model", model,
                    "--prompt", prompt,
                    "--output-tokens", str(output_tokens),
                    "--batch-size", str(bs),
                    "--repeats", str(repeats),
                    "--warmup", str(warmup),
                    "--gpu", str(gpus[0]),
                    "--output", archive_path,
                    "--no-upload",
                ]
            else:
                cmd = [
                    python_exe,
                    str(root / "sce_multi_gpu.py"),
                    "--gpus", ",".join(str(i) for i in gpus),
                    "--vendor", vendor,
                    "--mode", mode,
                    "--model", model,
                    "--prompt", prompt,
                    "--batch-size", str(bs),
                    "--precision", prec,
                    "--max-new-tokens", str(output_tokens),
                    "--repeats", str(repeats),
                    "--warmup", str(warmup),
                    "--output", archive_path,
                ]
            plan.append(SweepPoint(batch_size=bs, precision=prec, engine=chosen, archive_name=archive_name, command=cmd))
    return plan


def read_archive_metrics(archive_path: Path) -> Dict[str, Any]:
    """Extract normalised throughput, latency and GPU energy metrics from either collector archive format."""
    with zipfile.ZipFile(archive_path, "r") as zf:
        raw = json.loads(zf.read("metrics.json").decode("utf-8"))

    # Multi-GPU archive schema (`scetes-multi-gpu/1`)
    if raw.get("schema") == "scetes-multi-gpu/1":
        per_gpu = raw.get("per_gpu_energy") or []
        throttled = any(bool(g.get("throttled")) for g in per_gpu)
        return {
            "schema": "scetes-multi-gpu/1",
            "gpu_vendor": raw.get("gpu_vendor"),
            "gpu_count": raw.get("gpu_count"),
            "throughput_tokens_s_median": raw.get("throughput_tokens_s_median"),
            "j_per_output_token": raw.get("j_per_output_token"),
            "latency_p50_s": raw.get("request_latency_p50_s"),
            "latency_p95_s": raw.get("request_latency_p95_s"),
            "throttled": throttled,
        }

    # Single-GPU `sce_infer.py` archive format
    summary = raw.get("summary") or raw
    tps = summary.get("throughput_tokens_s_median") or summary.get("tokens_per_s_median")
    jpt = summary.get("j_per_output_token_median") or summary.get("gpu_energy_j_per_output_token_median") or summary.get("j_per_output_token")
    p50 = summary.get("latency_p50_s") or summary.get("request_latency_p50_s")
    p95 = summary.get("latency_p95_s") or summary.get("request_latency_p95_s")
    throttled = bool(summary.get("throttled") or summary.get("any_throttled"))
    return {
        "schema": raw.get("schema", "sce-infer/1"),
        "gpu_vendor": "nvidia",
        "gpu_count": 1,
        "throughput_tokens_s_median": tps,
        "j_per_output_token": jpt,
        "latency_p50_s": p50,
        "latency_p95_s": p95,
        "throttled": throttled,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_sweep(
    plan: Sequence[SweepPoint],
    out_dir: Path,
    runner: Optional[Callable[[List[str]], None]] = None,
) -> Dict[str, Any]:
    """Execute each planned configuration, collect archive metrics and write JSON/CSV/SHA256SUMS."""
    out_dir.mkdir(parents=True, exist_ok=True)
    exec_fn = runner or (lambda cmd: subprocess.run(cmd, check=True))

    rows: List[Dict[str, Any]] = []
    for pt in plan:
        exec_fn(pt.command)
        archive_path = out_dir / pt.archive_name
        metrics = read_archive_metrics(archive_path)
        rows.append({
            "batch_size": pt.batch_size,
            "precision": pt.precision,
            "engine": pt.engine,
            "archive": pt.archive_name,
            **metrics,
        })

    valid_tps = [r for r in rows if isinstance(r.get("throughput_tokens_s_median"), (int, float))]
    valid_jpt = [r for r in rows if isinstance(r.get("j_per_output_token"), (int, float)) and r["j_per_output_token"] > 0]
    best_tps = max(valid_tps, key=lambda r: r["throughput_tokens_s_median"]) if valid_tps else None
    best_jpt = min(valid_jpt, key=lambda r: r["j_per_output_token"]) if valid_jpt else None

    summary = {
        "schema": "scetes-sweep/1",
        "collector_version": VERSION,
        "configurations": len(rows),
        "fastest": (
            {"batch_size": best_tps["batch_size"], "precision": best_tps["precision"], "throughput_tokens_s_median": best_tps["throughput_tokens_s_median"]}
            if best_tps else None
        ),
        "lowest_energy_per_token": (
            {"batch_size": best_jpt["batch_size"], "precision": best_jpt["precision"], "j_per_output_token": best_jpt["j_per_output_token"]}
            if best_jpt else None
        ),
        "note": "Measured on the specified local hardware only. Output quality and TCO are not measured by this sweep.",
        "rows": rows,
    }

    json_path = out_dir / "sweep_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    csv_path = out_dir / "sweep_summary.csv"
    fieldnames = [
        "batch_size", "precision", "engine", "archive", "gpu_vendor", "gpu_count",
        "throughput_tokens_s_median", "j_per_output_token", "latency_p50_s", "latency_p95_s", "throttled",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})

    checksum_targets = [out_dir / r["archive"] for r in rows] + [json_path, csv_path]
    lines = [f"{_sha256_file(p)}  {p.name}" for p in checksum_targets]
    (out_dir / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SCETES batch-size & precision sweep runner")
    parser.add_argument("--model", required=True, help="Hugging Face model identifier or local path")
    parser.add_argument("--prompt", default="Explain how a refrigerator works.", help="Prompt kept in memory only")
    parser.add_argument("--batch-sizes", default="1,8,32", help="Comma-separated batch sizes, e.g. 1,8,32")
    parser.add_argument("--precisions", default="fp16", help="Comma-separated precisions: fp16,bf16,fp32")
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--gpus", default="0", help="Comma-separated GPU indices, e.g. 0 or 0,1")
    parser.add_argument("--vendor", default="auto", choices=["auto", "nvidia", "amd"])
    parser.add_argument("--mode", default="data-parallel", choices=["data-parallel", "tensor-parallel"])
    parser.add_argument("--engine", default="auto", choices=["auto", "infer", "multi"])
    parser.add_argument("--out-dir", default="sweep_out", help="Directory for archives and sweep summary")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without running them")
    args = parser.parse_args(argv)

    batch_sizes = parse_batch_sizes(args.batch_sizes)
    precisions = parse_precisions(args.precisions)
    gpus = parse_gpu_indices(args.gpus)
    out_dir = Path(args.out_dir)

    plan = build_sweep_plan(
        model=args.model,
        prompt=args.prompt,
        batch_sizes=batch_sizes,
        precisions=precisions,
        output_tokens=args.output_tokens,
        repeats=args.repeats,
        warmup=args.warmup,
        gpus=gpus,
        vendor=args.vendor,
        mode=args.mode,
        out_dir=out_dir,
        engine=args.engine,
    )

    if args.dry_run:
        # Never echo prompt text verbatim in stdout logs; show structured plan summary.
        redacted = [
            {"batch_size": p.batch_size, "precision": p.precision, "engine": p.engine, "archive": p.archive_name}
            for p in plan
        ]
        print(json.dumps({"dry_run": True, "configurations": len(plan), "plan": redacted}, indent=2))
        return 0

    summary = run_sweep(plan, out_dir)
    print(json.dumps({
        "configurations": summary["configurations"],
        "fastest": summary["fastest"],
        "lowest_energy_per_token": summary["lowest_energy_per_token"],
        "out_dir": str(out_dir),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
