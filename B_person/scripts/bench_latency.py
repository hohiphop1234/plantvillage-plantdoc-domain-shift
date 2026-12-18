#!/usr/bin/env python3
"""
scripts/bench_latency.py — CPU latency benchmark (PLAN_v4 §8)

Protocol:
  CPU, batch=1, 224x224, torch.no_grad(), 50 warmup + 300 measured
  Repeat 3 runs in same env, report median ± MAD and p95
  Also report #params, model size MB

Why median ± MAD: CPU on Kaggle is shared, median more robust than mean.

Usage:
  python scripts/bench_latency.py --checkpoint checkpoints/S0_baseline.../best.pt \
    --arch resnet18 --repeat 3
"""
from __future__ import annotations
import argparse
import csv
import statistics
from pathlib import Path
import sys
import time

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils import ensure_dir
from src.models import build_model


def bench_once(model, device="cpu", image_size=224, warmup=50, measured=300):
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)

    # Measure
    times_ms = []
    with torch.no_grad():
        for _ in range(measured):
            t0 = time.perf_counter()
            _ = model(dummy)
            times_ms.append((time.perf_counter() - t0) * 1000)

    return times_ms


def median_mad(arr):
    med = statistics.median(arr)
    mad = statistics.median([abs(x - med) for x in arr])
    return med, mad


def model_info(model):
    n_params = sum(p.numel() for p in model.parameters())
    # Size: save to temp, measure bytes
    import io
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    size_mb = len(buf.getvalue()) / (1024 * 1024)
    return n_params, size_mb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint .pt (optional)")
    parser.add_argument("--arch", type=str, default="resnet18")
    parser.add_argument("--num-classes", type=int, default=24)
    parser.add_argument("--repeat", type=int, default=3, help="Number of bench repetitions")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--measured", type=int, default=300)
    parser.add_argument("--out", type=str, default="results/latency.csv")
    args = parser.parse_args()

    device = "cpu"
    print(f"Latency bench | CPU only | batch=1, {args.image_size}x{args.image_size} | "
          f"warmup {args.warmup} + measured {args.measured} x {args.repeat} repeats")

    # CPU info
    try:
        import platform
        cpu_model = platform.processor() or "unknown"
    except Exception:
        cpu_model = "unknown"
    print(f"CPU: {cpu_model} | threads: {torch.get_num_threads()}")

    model = build_model(args.arch, num_classes=args.num_classes)
    if args.checkpoint and Path(args.checkpoint).exists():
        state = torch.load(args.checkpoint, map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("Using pretrained weights (no checkpoint supplied)")

    model.to(device).eval()

    # Collect all repeats
    all_times = []
    run_stats = []

    for r in range(args.repeat):
        times = bench_once(model, device=device, image_size=args.image_size,
                           warmup=args.warmup, measured=args.measured)
        med, mad = median_mad(times)
        p95 = float(np.percentile(times, 95))
        all_times.extend(times)
        run_stats.append({"repeat": r, "median_ms": med, "mad_ms": mad, "p95_ms": p95,
                          "mean_ms": float(np.mean(times))})
        print(f"  Run {r}: median={med:.2f} mad={mad:.2f} p95={p95:.2f} ms (mean {np.mean(times):.2f})")

    overall_med, overall_mad = median_mad(all_times)
    overall_p95 = float(np.percentile(all_times, 95))
    n_params, size_mb = model_info(model)

    print(f"\nOVERALL: median={overall_med:.2f} ± {overall_mad:.2f} ms  p95={overall_p95:.2f} ms")
    print(f"  Params: {n_params:,}  |  Size: {size_mb:.2f} MB")

    # Write CSV
    out_path = ensure_dir(Path(args.out).parent) / Path(args.out).name
    row = {
        "arch": args.arch,
        "checkpoint": args.checkpoint or "pretrained",
        "cpu_model": cpu_model,
        "num_threads": torch.get_num_threads(),
        "params": n_params,
        "size_mb": round(size_mb, 2),
        "median_ms": round(overall_med, 2),
        "mad_ms": round(overall_mad, 2),
        "p95_ms": round(overall_p95, 2),
        "mean_ms": round(float(np.mean(all_times)), 2),
        "warmup": args.warmup,
        "measured": args.measured,
        "repeats": args.repeat,
    }
    header_exists = out_path.exists()
    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not header_exists:
            w.writeheader()
        w.writerow(row)
    print(f"Appended -> {out_path}")


if __name__ == "__main__":
    main()
