#!/usr/bin/env python3
"""Perfetto UI time mapper for LLM torch profiler traces.

Converts absolute trace timestamps to Perfetto UI relative time,
and prints time ranges for key structures (forward passes, layers).

Usage:
  python3 perfetto_time_mapper.py \
    --trace /path/to/TP-0.trace.json.gz \
    --config /path/to/config.json \
    --fwd-pass 5 \
    --layers 2,3,38,42
"""

import argparse
import gzip
import json
import sys

from model_profiles import (
    get_profile,
    infer_profile,
    kernel_coverage,
    last_kernel_end,
    layer_label,
    normalize_compress_ratios,
    normalize_model_config,
    resolve_layer_trace,
    select_gpu,
    trace_time_bounds,
)


def load_trace(path):
    with gzip.open(path, "rt") if path.endswith(".gz") else open(path) as f:
        data = json.load(f)
    events = data if isinstance(data, list) else data.get("traceEvents", [])
    return events


def main():
    ap = argparse.ArgumentParser(description="Perfetto UI time mapper")
    ap.add_argument("--trace", required=True, help="Path to .trace.json(.gz)")
    ap.add_argument("--config", default=None, help="Path to model config.json")
    ap.add_argument(
        "--profile",
        default=None,
        help="Model profile name (dsv41, dsv4_csa_hca, dsv3_mla, generic). "
        "Auto-inferred from config if not specified.",
    )
    ap.add_argument(
        "--anchor-kernel",
        default=None,
        help="Override anchor kernel substring for layer boundary detection",
    )
    ap.add_argument(
        "--fwd-pass",
        type=int,
        default=None,
        help="Forward pass index to show layer detail",
    )
    ap.add_argument(
        "--layers",
        default=None,
        help="Comma-separated layer IDs to highlight (e.g. 2,3,38,42)",
    )
    ap.add_argument(
        "--num-layers", type=int, default=None, help="Override number of layers"
    )
    ap.add_argument("--blocks-per-layer", type=int, default=None)
    ap.add_argument("--anchor-offset", type=int, default=0)
    ap.add_argument(
        "--extra-anchors-per-pass",
        type=int,
        default=0,
        help="Verified post-stack matches per pass; the first closes the last layer",
    )
    ap.add_argument("--pid", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    events = load_trace(args.trace)
    gpu = select_gpu(events, args.pid, args.device)

    trace_start, trace_end = trace_time_bounds(events)
    trace_dur_s = (trace_end - trace_start) / 1e6

    # Resolve profile
    config = {}
    if args.config:
        with open(args.config) as f:
            config = normalize_model_config(json.load(f))

    if args.profile:
        profile = get_profile(args.profile)
    else:
        profile = infer_profile(config)

    compress_ratios = normalize_compress_ratios(config, args.num_layers)
    num_hash_layers = config.get("num_hash_layers", 0)
    num_layers = args.num_layers or config.get("num_hidden_layers")
    if not num_layers or num_layers < 1:
        raise ValueError("Verified layer count required: pass --num-layers or --config")
    selected_kernel_count = len(gpu)
    gpu, anchor_indices, profile, anchor_kernel = resolve_layer_trace(
        gpu,
        profile,
        config,
        num_layers,
        args.anchor_kernel,
        args.blocks_per_layer,
        args.anchor_offset,
        args.extra_anchors_per_pass,
    )

    bpl = profile.blocks_per_layer
    blocks_per_pass = num_layers * bpl
    n_passes = (len(anchor_indices) - 1) // blocks_per_pass

    print(f"Trace: {args.trace}")
    print(f"Profile: {profile.name}, anchor: {anchor_kernel}")
    print(f"Perfetto 时间范围: 0.000s ~ {trace_dur_s:.6f}s")
    print(
        f"GPU kernels: {selected_kernel_count}, anchor blocks: {len(anchor_indices) - 1}"
    )
    print(f"Forward passes: {n_passes}")

    # All forward passes
    print(
        f"\n{'Fwd#':>5s}  {'Perfetto Start':>15s}  {'Perfetto End':>13s}  {'Duration':>10s}"
    )
    print("-" * 50)
    for p in range(n_passes):
        base = p * blocks_per_pass
        if base + blocks_per_pass >= len(anchor_indices):
            break
        first_k = gpu[anchor_indices[base]]
        end_us = last_kernel_end(
            gpu[anchor_indices[base] : anchor_indices[base + blocks_per_pass]]
        )
        start_s = (first_k.get("ts", 0) - trace_start) / 1e6
        end_s = (end_us - trace_start) / 1e6
        dur_ms = (end_s - start_s) * 1000
        print(f"  {p:>3d}  {start_s:>13.6f}s  {end_s:>11.6f}s  {dur_ms:>8.1f}ms")

    # Per-layer detail for chosen forward pass
    if args.fwd_pass is not None:
        p = args.fwd_pass
        base = p * blocks_per_pass
        if not 0 <= p < n_passes:
            print(f"ERROR: fwd_pass {p} out of range", file=sys.stderr)
            sys.exit(1)

        highlight = set()
        if args.layers:
            highlight = {int(x) for x in args.layers.split(",")}
            if any(layer < 0 or layer >= num_layers for layer in highlight):
                ap.error(f"--layers entries must be in [0, {num_layers})")

        print(f"\nForward Pass #{p} — Perfetto 相对时间:")
        print(
            f"{'L':>3s} {'c_r':>4s} {'Perfetto Start':>15s} {'Perfetto End':>13s} "
            f"{'Wall(ms)':>9s} {'SumDur(ms)':>10s} {'Union(ms)':>10s} {'Gap(ms)':>9s} {'Extra(ms)':>10s} {'Note'}"
        )
        print("-" * 75)

        for layer_id in range(num_layers):
            b1 = base + layer_id * bpl
            b2_end = base + (layer_id + 1) * bpl
            if b2_end >= len(anchor_indices):
                break

            first_k = gpu[anchor_indices[b1]]
            selected = gpu[anchor_indices[b1] : anchor_indices[b2_end]]
            end_us = last_kernel_end(selected)
            union, gap, extra = kernel_coverage(selected)

            start_s = (first_k.get("ts", 0) - trace_start) / 1e6
            end_s = (end_us - trace_start) / 1e6
            wall_ms = (end_s - start_s) * 1000

            sum_dur = sum(
                gpu[j].get("dur", 0)
                for j in range(anchor_indices[b1], anchor_indices[b2_end])
            )
            sum_ms = sum_dur / 1000

            cr = compress_ratios[layer_id] if layer_id < len(compress_ratios) else -1

            note = ""
            if layer_id in highlight:
                note = "◀"
            note += " " + layer_label(
                layer_id, cr, num_layers, num_hash_layers, profile.role(layer_id)
            )

            print(
                f"  {layer_id:>2d}  {cr:>3d}  {start_s:>13.6f}s  {end_s:>11.6f}s  "
                f"{wall_ms:>8.2f}  {sum_ms:>9.2f}  "
                f"{union/1000:>9.2f}  {gap/1000:>8.2f}  {extra/1000:>9.2f}  {note}"
            )

    print(f"\n提示: 在 Perfetto UI 中拖到对应时间范围即可查看")


if __name__ == "__main__":
    main()
