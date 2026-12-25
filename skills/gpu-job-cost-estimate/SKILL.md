---
name: gpu-job-cost-estimate
description: "Estimate what a planned GPU benchmark, profiling, or serving run would cost to rent from tracked cloud GPU providers. Use after the GPU type and run length are known, or when the user asks what a benchmark sweep or deployment would cost on rented GPUs."
---

# GPU Job Cost Estimate

## Overview

Use this after a benchmark plan, capacity plan, or deployment choice names
the GPU and roughly how long the run will take. It answers what that run
would cost to rent among tracked cloud providers, with each price's vendor
source page and check time. It does not choose launch flags, measure
performance, or replace the benchmark and profiler skills.

Prices come from Lantern Works, a free GPU rental price service for agents.
Prices are refreshed regularly, with each price's age shown. "Cheapest"
always means cheapest among tracked providers, not the whole market.

## Connect

No API key is needed.

- Hosted endpoint (nothing to install):
  `https://lantern-works-mcp.lantern-works.workers.dev/mcp`
  The hosted endpoint adds optional price watches and alerts.
- Local package (read-only): `uvx lantern-works-deals-mcp`
- Setup for each client: <https://thelanternworks.com/install/>
- Without MCP, the same data is a public JSON feed:
  <https://thelanternworks.com/api/v1/gpu-prices.json>

## First call

Estimate the cost of one job, not the hourly rate:

```text
estimate_job_cost(gpu_family="A100", job_hours=8)
```

It returns the cost of one 8-hour A100 job among tracked providers, lowest
current compute subtotal first. The compute subtotal excludes storage,
egress, vCPU/RAM add-ons and tax; check `missing_costs` before quoting a
total. Use `gpus_per_job` for multi-GPU runs, and `min_vram_gb` when the
plan needs a minimum card size, for example `min_vram_gb=80`.

Related calls:

- `compare_gpu_prices(gpu="H100")`: hourly rates for one GPU model, cheapest first.
- `find_available_gpus(gpu="H100", gpus=8)`: which tracked providers confirm that many GPUs in stock right now. Rows without a usable stock reading are reported as unknown, not as available.
- `get_price_changes(gpu="H100")`: which tracked rates moved between recent snapshots.

## Workflow

1. Take the GPU model, GPU count, and expected run length from the benchmark
   or deployment plan. For a sweep, add up the planned runs or pass the total
   hours.
2. Call `estimate_job_cost` with that GPU and duration.
3. If the run needs a specific GPU count free now, call `find_available_gpus`.
4. Report the estimate with its assumptions: GPU, count, hours, tier
   (on-demand, community, or interruptible), vendor source page, check time,
   and which costs are excluded.

## Evidence to keep

- GPU model, GPU count, and duration used for the estimate.
- Vendor, compute subtotal, tier, source URL, and check time for each quoted row.
- Whether a quoted row was flagged stale, or stock was unknown.
- Costs the result lists as missing.

Keep a rental estimate separate from measured benchmark results. A price
estimate is not evidence of throughput or performance.
