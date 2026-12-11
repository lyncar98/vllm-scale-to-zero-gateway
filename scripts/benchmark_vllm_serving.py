"""OpenAI-compatible SSE throughput, latency, comparability, cold-boot, and prefix-cache benchmark CLI.

Zero external dependencies (Python 3.11+ standard library only).

Supports:
  1. `--reference-report` (no GPU or server needed): prints our measured single-GPU
     AWS `g7.2xlarge` (1x NVIDIA RTX PRO 4500 Blackwell 32 GiB, $2.52/hr On-Demand)
     concurrency sweep (`c = 1, 8, 32, 64`), cross-checkpoint comparability notes,
     7-call chained agentic prefix-cache results, and warm-vs-cold fleet scaling math
     on `ChatLPO/qwen36-chile-sft-v3-nvfp4` (`vLLM 0.34.0`).
  2. Live SSE concurrency benchmarking against any OpenAI-compatible `/v1/chat/completions`
     endpoint (gateway or direct vLLM), enforcing `n >= 100` sample-size discipline before
     reporting `p99` tail percentiles.

Usage:
    python scripts/benchmark_vllm_serving.py --reference-report
    python scripts/benchmark_vllm_serving.py --base-url http://localhost:8080 --model qwen36-nvfp4 --concurrencies 1,8,32 --min-requests 100
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import ssl
import sys
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any

G7_2XLARGE_HOURLY_USD = 2.52
MIN_SAMPLES_FOR_P99 = 100

# Measured cold-start components on AWS EKS g7.2xlarge (vLLM 0.34.0, 21.81 GiB NVFP4):
COLD_BOOT_S3_TO_NVME_SYNC_S = 25.0
COLD_BOOT_SHARD_LOAD_S = 8.2
COLD_BOOT_COMPILE_AND_CUDAGRAPH_S = 159.8  # cached on NVMe across warm pod restarts
POD_COLD_BOOT_WARM_NODE_S = (
    COLD_BOOT_S3_TO_NVME_SYNC_S + COLD_BOOT_SHARD_LOAD_S + COLD_BOOT_COMPILE_AND_CUDAGRAPH_S
)  # 193.0s total pod cold boot on a running node
KARPENTER_EC2_PROVISION_S = 90.0  # typical g7.2xlarge NodeClaim -> Ready (~90-150s)


@dataclass(frozen=True)
class RequestMetrics:
    ok: bool
    status: int
    ttft_s: float
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    error: str = ""


def percentile(values: list[float], p: float) -> float:
    """Linearly interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def summarize_latencies(
    values: list[float],
    *,
    digits: int = 3,
    min_samples_for_p99: int = MIN_SAMPLES_FOR_P99,
) -> dict[str, Any]:
    """Summarize latencies without fabricating `p99` on small samples (`n < 100`).

    At `n = 1` or `n = 8`, computing a 99th percentile just echoes the single sample
    or near-maximum. `p99` is populated only when `len(values) >= min_samples_for_p99`;
    smaller runs report `p50` (median) and `max` explicitly.
    """
    n = len(values)
    if n == 0:
        return {"n": 0, "p50": 0.0, "max": 0.0, "p99": None}
    p50 = round(percentile(values, 50.0), digits)
    max_v = round(max(values), digits)
    p99 = round(percentile(values, 99.0), digits) if n >= min_samples_for_p99 else None
    return {"n": n, "p50": p50, "max": max_v, "p99": p99}


def compute_usd_per_1m_output_tokens(
    output_tok_s: float,
    hourly_usd: float = G7_2XLARGE_HOURLY_USD,
) -> float:
    """Compute GPU compute cost per 1,000,000 generated tokens at sustained throughput."""
    if output_tok_s <= 0:
        raise ValueError("output_tok_s must be positive")
    if hourly_usd < 0:
        raise ValueError("hourly_usd cannot be negative")
    usd_per_sec = hourly_usd / 3600.0
    return round((usd_per_sec / output_tok_s) * 1_000_000.0, 3)


def compute_cost_per_successful_task(
    cost_per_attempt_usd: float,
    task_pass_rate: float,
) -> float:
    """Compute *marginal* active GPU cost per successful multi-call teacher task (`cost / task_pass_rate`).

    Note on Part 3 reconciliation: Part 3 defined *total* cost per successful teacher task as
    total inference-delivery spend (including idle baseline pod floor, e.g. `$60.48/day` for
    1 always-warm `$2.52/hr` `g7.2xlarge`) divided by successful unique teacher tasks. This
    helper returns the *marginal* active GPU compute component (including failed/retried runs).

    IMPORTANT: `task_pass_rate` must be an *end-to-end task-level* pass rate across the
    complete multi-call workflow (e.g., `45 / 64 = 70.31%` across all 7 calls of an annual
    plan + 6 unit plans), NOT a single-call per-item benchmark average (`90.97%`).
    """
    if cost_per_attempt_usd < 0:
        raise ValueError("cost_per_attempt_usd must be >= 0")
    if not (0.0 < task_pass_rate <= 1.0):
        raise ValueError("task_pass_rate must be in (0, 1]")
    return round(cost_per_attempt_usd / task_pass_rate, 4)


def compute_compound_task_pass_rate(per_call_pass_rates: list[float]) -> float:
    """Compute the naive independent-call compound pass probability `prod(p_i)` across a multi-call workflow.

    Useful as an analytical reference alongside empirical end-to-end multi-call task audits:
      - `0.9097 ** 7 = 0.5156` (if 7 calls failed independently at the mixed 90.97% per-item rate; `(282/310)**7 = 0.5155`)
      - `0.984375 * (0.927083 ** 6) = 0.6250` (1 annual outline + 6 unit plans under independence,
        vs. `45 / 64 = 0.7031` measured empirically when unit defects correlate by course).
    """
    if not per_call_pass_rates:
        raise ValueError("per_call_pass_rates must be non-empty")
    prod = 1.0
    for r in per_call_pass_rates:
        if not (0.0 < r <= 1.0):
            raise ValueError(f"each per-call pass rate must be in (0, 1], got {r}")
        prod *= r
    return round(prod, 4)


def audit_baseline_comparability(
    candidate: dict[str, Any],
    reference: dict[str, Any],
    *,
    max_token_length_drift: float = 0.05,
) -> dict[str, Any]:
    """Check whether two serving benchmark points are apples-to-apples comparable.

    Prevents two common attribution errors:
      1. Blaming a small throughput delta (e.g. -2.7% at c=32) on a single server flag
         (`--enable-prefix-caching`) when the reference ran a different checkpoint /
         quantization recipe (`nvidia/Qwen3.6-35B-A3B-NVFP4` W4A4 vs ModelOpt `W4A16_NVFP4`).
      2. Computing a decode-throughput "parity %" between runs with different output
         budgets (e.g. `1,250` output tokens at `c=64` vs `2,500` output tokens at `c=32`,
         which doubles the prefill-to-decode ratio from `1.03:1` to `2.06:1`).
    """
    confounders: list[str] = []
    cand_ckpt = candidate.get("checkpoint")
    ref_ckpt = reference.get("checkpoint")
    if cand_ckpt and ref_ckpt and cand_ckpt != ref_ckpt:
        confounders.append(f"checkpoint_differs ({cand_ckpt} vs {ref_ckpt})")

    if (
        "prefix_caching_enabled" in candidate
        and "prefix_caching_enabled" in reference
        and bool(candidate["prefix_caching_enabled"]) != bool(reference["prefix_caching_enabled"])
    ):
        confounders.append(
            f"prefix_caching_flag_differs (candidate={candidate['prefix_caching_enabled']} "
            f"vs reference={reference['prefix_caching_enabled']})"
        )

    cand_in = float(candidate.get("avg_input_tokens") or 0.0)
    ref_in = float(reference.get("avg_input_tokens") or 0.0)
    if cand_in > 0 and ref_in > 0:
        in_drift = abs(cand_in - ref_in) / ref_in
        if in_drift > max_token_length_drift:
            confounders.append(
                f"input_length_drift ({cand_in:.0f} vs {ref_in:.0f} tok, {in_drift * 100:.1f}%)"
            )

    cand_out = float(candidate.get("avg_output_tokens") or 0.0)
    ref_out = float(reference.get("avg_output_tokens") or 0.0)
    output_length_mismatch = False
    if cand_out > 0 and ref_out > 0:
        out_drift = abs(cand_out - ref_out) / ref_out
        if out_drift > max_token_length_drift:
            output_length_mismatch = True
            confounders.append(
                f"output_length_mismatch ({cand_out:.0f} vs {ref_out:.0f} tok, {out_drift * 100:.1f}%)"
            )

    cand_tps = float(candidate.get("output_tok_s") or 0.0)
    ref_tps = float(reference.get("output_tok_s") or 0.0)
    # Suppress decode-throughput parity ratio altogether when output lengths do not match.
    parity_pct = (
        round((cand_tps / ref_tps) * 100.0, 1)
        if (cand_tps > 0 and ref_tps > 0 and not output_length_mismatch)
        else None
    )

    return {
        "strictly_comparable": len(confounders) == 0,
        "shape_matched": not output_length_mismatch,
        "output_tok_s_ratio_pct": parity_pct,
        "confounders": confounders,
    }


def _replica_courses_wall_s(
    n_courses: int,
    *,
    single_course_serial_s: float,
    four_course_pipelined_s: float,
    apply_unpinned_penalty: bool = False,
    unpinned_prefill_penalty_factor: float = 1.15,
) -> float:
    """Wall time for a single active replica to complete `n_courses` assigned courses."""
    if n_courses <= 0:
        return 0.0
    marginal_pipelined_course_s = (four_course_pipelined_s - single_course_serial_s) / 3.0
    if n_courses == 1:
        wall_s = single_course_serial_s
    else:
        full_batches, rem = divmod(n_courses, 4)
        rem_s = (
            0.0
            if rem == 0
            else single_course_serial_s + (rem - 1) * marginal_pipelined_course_s
        )
        wall_s = full_batches * four_course_pipelined_s + rem_s
    if apply_unpinned_penalty:
        wall_s *= unpinned_prefill_penalty_factor
    return wall_s


def _simulate_shared_queue_cold_scale_out(
    *,
    courses: int,
    total_replicas: int,
    warm_replicas: int,
    boot_s: float,
    single_course_serial_s: float,
    four_course_pipelined_s: float,
    apply_unpinned_penalty: bool,
    unpinned_prefill_penalty_factor: float,
) -> tuple[float, int]:
    """Simulate a shared work queue where `warm_replicas` work continuously while cold pods boot.

    During `[0, boot_s)`, each already-warm replica repeatedly pulls up to 4 courses per
    pipelined wave (`four_course_pipelined_s`, e.g. `28.86s`). When the `total_replicas - warm_replicas`
    newly booted pods pass readiness at `t = boot_s`, any remaining unclaimed courses in the
    shared queue spread across available pods.

    Returns `(wall_time_s, unclaimed_courses_at_boot)`.
    """
    if total_replicas <= warm_replicas or boot_s <= 0.0:
        active = max(total_replicas, 1)
        per_pod = math.ceil(courses / active)
        return (
            _replica_courses_wall_s(
                per_pod,
                single_course_serial_s=single_course_serial_s,
                four_course_pipelined_s=four_course_pipelined_s,
                apply_unpinned_penalty=apply_unpinned_penalty and active > 1,
                unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
            ),
            0,
        )

    if warm_replicas <= 0:
        per_pod = math.ceil(courses / total_replicas)
        post_boot_s = _replica_courses_wall_s(
            per_pod,
            single_course_serial_s=single_course_serial_s,
            four_course_pipelined_s=four_course_pipelined_s,
            apply_unpinned_penalty=apply_unpinned_penalty and total_replicas > 1,
            unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
        )
        return boot_s + post_boot_s, courses

    wave_s = four_course_pipelined_s * (
        unpinned_prefill_penalty_factor if (apply_unpinned_penalty and warm_replicas > 1) else 1.0
    )
    # Number of 4-course waves started strictly before `boot_s` by each warm replica:
    # waves start at t = 0, wave_s, 2*wave_s, ..., (waves_started - 1)*wave_s < boot_s.
    waves_started_per_warm = math.floor(boot_s / wave_s) + 1
    remaining = courses
    warm_finish_times: list[float] = [0.0] * warm_replicas

    for w in range(waves_started_per_warm):
        t_start = w * wave_s
        if t_start >= boot_s or remaining <= 0:
            break
        for r_idx in range(warm_replicas):
            if remaining <= 0:
                break
            take = min(4, remaining)
            remaining -= take
            dur = _replica_courses_wall_s(
                take,
                single_course_serial_s=single_course_serial_s,
                four_course_pipelined_s=four_course_pipelined_s,
                apply_unpinned_penalty=apply_unpinned_penalty and warm_replicas > 1,
                unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
            )
            warm_finish_times[r_idx] = t_start + dur

    if remaining <= 0:
        # Already-warm replicas claimed every course before the cold pods finished booting!
        return max(warm_finish_times), 0

    # At `t = boot_s`, `cold_replicas` become free immediately at `boot_s`, while each warm
    # replica becomes free at `max(boot_s, warm_finish_times[i])`. Assign remaining courses
    # greedily in up-to-4-course waves or balanced chunks across the newly ready fleet.
    cold_replicas = total_replicas - warm_replicas
    ready_times = [boot_s] * cold_replicas + [max(boot_s, t) for t in warm_finish_times]
    # Balanced distribution across pods ready at/near `boot_s`: prioritize newly idle pods first
    ready_times.sort()
    unclaimed_at_boot = remaining

    # Allocate remaining courses across total_replicas to minimize max completion time:
    # newly ready pods (at `boot_s`) take first share; only spill onto busy warm pods if needed.
    base_share, extra = divmod(remaining, cold_replicas)
    if base_share <= 4:
        # Newly booted pods alone absorb `remaining` faster or equal without waiting on in-flight warm wave
        cold_Loads = [base_share + (1 if i < extra else 0) for i in range(cold_replicas)]
        cold_done = max(
            boot_s
            + _replica_courses_wall_s(
                ld,
                single_course_serial_s=single_course_serial_s,
                four_course_pipelined_s=four_course_pipelined_s,
                apply_unpinned_penalty=apply_unpinned_penalty and total_replicas > 1,
                unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
            )
            for ld in cold_Loads
        )
        return max(max(warm_finish_times), cold_done), unclaimed_at_boot

    # Otherwise spread remaining across all `total_replicas` from their ready timestamps
    all_base, all_extra = divmod(remaining, total_replicas)
    loads = [all_base + (1 if i < all_extra else 0) for i in range(total_replicas)]
    finish_all = max(
        ready_times[i]
        + _replica_courses_wall_s(
            loads[i],
            single_course_serial_s=single_course_serial_s,
            four_course_pipelined_s=four_course_pipelined_s,
            apply_unpinned_penalty=apply_unpinned_penalty and total_replicas > 1,
            unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
        )
        for i in range(total_replicas)
    )
    return max(max(warm_finish_times), finish_all), unclaimed_at_boot


def estimate_fleet_batch_wall_time(
    *,
    courses: int,
    replicas: int,
    single_course_serial_s: float = 14.65,
    four_course_pipelined_s: float = 28.86,
    sticky_prefix_routing: bool = True,
    unpinned_prefill_penalty_factor: float = 1.15,
    pod_cold_boot_s: float = POD_COLD_BOOT_WARM_NODE_S,
    node_provision_s: float = KARPENTER_EC2_PROVISION_S,
    baseline_warm_replicas: int = 1,
) -> dict[str, Any]:
    """Estimate multi-course batch wall time across `replicas` with a shared work queue.

    Why linear `courses * 7.22s / replicas` mispredicts real wall time:
      1. Discrete wave & critical-path floor: even on 16 warm replicas, 40 courses assign
         `ceil(40 / 16) = 3` courses to the busiest replica (`24.1s`), and a single 7-call
         chained course cannot complete faster than `single_course_serial_s` (`14.65s`).
      2. Cross-replica prefix-cache dilution: without course-sticky routing, round-robin
         load balancing scatters Calls 2..7 across pods and loses intra-course KV reuse.
      3. Shared-queue cold-boot dynamics: while extra replicas boot (`~193.0s` pod cold boot
         on warm EC2, or `~283.0s` with Karpenter node provisioning), the `baseline_warm_replicas`
         do NOT sit idle — 1 warm pod drains ~24–28 courses by `t=193s` (finishing 40 courses
         around `~207.7s` on 16 pods) and claims all 40 courses by `t=259.7s < 283s` (`288.6s`,
         a virtual tie with 1 pod — reactive scale-out from zero buys ~0s on one school batch).
    """
    if courses <= 0 or replicas <= 0:
        raise ValueError("courses and replicas must be positive")
    if baseline_warm_replicas < 0:
        raise ValueError("baseline_warm_replicas must be >= 0")

    max_courses_per_replica = math.ceil(courses / replicas)
    apply_unpinned = (not sticky_prefix_routing) and replicas > 1
    warm_s = _replica_courses_wall_s(
        max_courses_per_replica,
        single_course_serial_s=single_course_serial_s,
        four_course_pipelined_s=four_course_pipelined_s,
        apply_unpinned_penalty=apply_unpinned,
        unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
    )

    cold_pod_only_s, unclaimed_warm_node = _simulate_shared_queue_cold_scale_out(
        courses=courses,
        total_replicas=replicas,
        warm_replicas=baseline_warm_replicas,
        boot_s=pod_cold_boot_s,
        single_course_serial_s=single_course_serial_s,
        four_course_pipelined_s=four_course_pipelined_s,
        apply_unpinned_penalty=not sticky_prefix_routing,
        unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
    )
    cold_from_zero_node_s, unclaimed_karpenter = _simulate_shared_queue_cold_scale_out(
        courses=courses,
        total_replicas=replicas,
        warm_replicas=baseline_warm_replicas,
        boot_s=node_provision_s + pod_cold_boot_s,
        single_course_serial_s=single_course_serial_s,
        four_course_pipelined_s=four_course_pipelined_s,
        apply_unpinned_penalty=not sticky_prefix_routing,
        unpinned_prefill_penalty_factor=unpinned_prefill_penalty_factor,
    )

    return {
        "courses": courses,
        "replicas": replicas,
        "baseline_warm_replicas": baseline_warm_replicas,
        "max_courses_on_busiest_replica": max_courses_per_replica,
        "sticky_prefix_routing": sticky_prefix_routing,
        "warm_fleet_wall_s": round(warm_s, 1),
        "warm_node_cold_pod_wall_s": round(cold_pod_only_s, 1),
        "unclaimed_courses_at_warm_node_boot": unclaimed_warm_node,
        "karpenter_scale_from_zero_wall_s": round(cold_from_zero_node_s, 1),
        "unclaimed_courses_at_karpenter_boot": unclaimed_karpenter,
    }


REFERENCE_BLACKWELL_G7_2XLARGE: dict[str, Any] = {
    "hardware": "AWS g7.2xlarge (1x NVIDIA RTX PRO 4500 Blackwell, 32 GiB GDDR7, SM120)",
    "hourly_usd_ondemand": G7_2XLARGE_HOURLY_USD,
    "runtime": "vllm/vllm-openai:v0.34.0 (--quantization modelopt_fp4 --moe-backend marlin --kv-cache-dtype fp8 --block-size 128)",
    "model": "ChatLPO/qwen36-chile-sft-v3-nvfp4 (21.81 GiB ModelOpt 0.49.0 W4A16_NVFP4 + FP8 attn)",
    "reference_baseline_model": "nvidia/Qwen3.6-35B-A3B-NVFP4 (ModelOpt 0.44.0 W4A4 NVFP4 + FP8 attn, --no-enable-prefix-caching)",
    "physical_fp8_kv_cache_tokens": 187_785,
    "cold_boot_profile_seconds": {
        "s3_to_nvme_sync_s": COLD_BOOT_S3_TO_NVME_SYNC_S,
        "safetensors_load_s": COLD_BOOT_SHARD_LOAD_S,
        "compile_and_51_cudagraphs_first_boot_s": COLD_BOOT_COMPILE_AND_CUDAGRAPH_S,
        "pod_cold_boot_on_warm_node_s": POD_COLD_BOOT_WARM_NODE_S,
        "karpenter_ec2_provision_typical_s": KARPENTER_EC2_PROVISION_S,
        "full_scale_from_zero_s": KARPENTER_EC2_PROVISION_S + POD_COLD_BOOT_WARM_NODE_S,
    },
    "concurrency_sweep_0pct_cache": [
        {
            "concurrency": 1,
            "num_requests": 1,
            "avg_input_tokens": 2575,
            "avg_output_tokens": 2500,
            "output_tok_s": 190.5,
            "total_tok_s": 386.7,
            "ttft_p50_s": 0.154,
            "ttft_max_s": 0.154,
            "ttft_p99_s": None,
            "itl_p50_ms": 5.19,
            "e2e_p50_s": 13.12,
            "e2e_max_s": 13.12,
            "e2e_p99_s": None,
            "peak_kv_cache_pct": 2.0,
            "usd_per_1m_output_tokens": 3.675,
            "comparability_note": "n=1 single-burst probe (p99 omitted for n<100); 190.5 vs 191.0 tok/s AWS nvidia/NVFP4 reference.",
        },
        {
            "concurrency": 8,
            "num_requests": 8,
            "avg_input_tokens": 2578,
            "avg_output_tokens": 2500,
            "output_tok_s": 700.6,
            "total_tok_s": 1423.2,
            "ttft_p50_s": 0.835,
            "ttft_max_s": 1.112,
            "ttft_p99_s": None,
            "itl_p50_ms": 11.08,
            "e2e_p50_s": 28.54,
            "e2e_max_s": 28.55,
            "e2e_p99_s": None,
            "peak_kv_cache_pct": 16.2,
            "usd_per_1m_output_tokens": 0.999,
            "comparability_note": "n=8 burst (report median/max, not p99); 700.6 vs 700.5 tok/s AWS nvidia/NVFP4 reference.",
        },
        {
            "concurrency": 32,
            "num_requests": 32,
            "avg_input_tokens": 2579,
            "avg_output_tokens": 2500,
            "output_tok_s": 1300.5,
            "total_tok_s": 2642.0,
            "ttft_p50_s": 2.498,
            "ttft_max_s": 4.382,
            "ttft_p99_s": None,
            "itl_p50_ms": 23.59,
            "e2e_p50_s": 61.45,
            "e2e_max_s": 61.52,
            "e2e_p99_s": None,
            "peak_kv_cache_pct": 64.6,
            "usd_per_1m_output_tokens": 0.538,
            "comparability_note": (
                "n=32 burst (p99 omitted for n<100). The -2.7% delta vs AWS 1,336.2 tok/s spans BOTH a different checkpoint "
                "(ModelOpt W4A16_NVFP4 fine-tune vs nvidia W4A4 NVFP4) AND --enable-prefix-caching ON vs OFF."
            ),
        },
        {
            "concurrency": 64,
            "num_requests": 64,
            "avg_input_tokens": 2579,
            "avg_output_tokens": 1250,
            "output_tok_s": 1240.8,
            "total_tok_s": 3800.9,
            "ttft_p50_s": 18.443,
            "ttft_max_s": 36.85,
            "ttft_p99_s": None,
            "itl_p50_ms": 25.12,
            "e2e_p50_s": 50.24,
            "e2e_max_s": 64.47,
            "e2e_p99_s": None,
            "peak_kv_cache_pct": 54.9,
            "peak_waiting_reqs_prefill_ramp": 51,
            "steady_state_waiting_reqs": 32,
            "usd_per_1m_output_tokens": 0.564,
            "comparability_note": (
                "Queue-stability overload test above --max-num-seqs=32 (0 preemptions, 0 errors). "
                "vllm:num_requests_waiting peaked at 51 during initial chunked-prefill admission "
                "(--max-num-batched-tokens=8192 admits ~3 of the 2,579-token prompts per step, so 13 were RUNNING "
                "and 51 WAITING when polled) before settling at 32 steady-state queued requests (64 - 32). "
                "Uses 1,250 output tokens (2.06:1 prefill:decode vs 1.03:1 at 2,500 out), so decode tok/s is NOT parity-comparable."
            ),
        },
    ],
    "chained_7call_annual_plan_prefix_cached": {
        "single_course_interactive_wall_s": 14.65,
        "single_course_gpu_cost_usd": 0.0103,
        "empirical_64task_448call_usable_pass_rate": 0.7031,
        "empirical_64task_isolated_mean_wall_s": 13.05,
        "empirical_64task_isolated_p50_wall_s": 10.25,
        "empirical_64task_isolated_raw_gpu_cost_usd": 0.0091,
        "empirical_64task_isolated_cost_per_usable_task_usd": compute_cost_per_successful_task(0.00914, 45 / 64),
        "single_course_cost_per_successful_task_usd": compute_cost_per_successful_task(0.0103, 45 / 64),
        "naive_independent_subsuite_7call_pass_rate": compute_compound_task_pass_rate(
            [63 / 64] + [356 / 384] * 6
        ),
        "naive_independent_9097_7call_pass_rate": compute_compound_task_pass_rate([0.9097] * 7),
        "single_course_cost_under_naive_9097_pow7_usd": compute_cost_per_successful_task(
            0.0103, compute_compound_task_pass_rate([0.9097] * 7)
        ),
        "per_item_heldout_310_pass_rate_not_task_level": 0.9097,
        "per_item_misapplied_cost_usd_warning_only": compute_cost_per_successful_task(0.0103, 0.9097),
        "four_course_batch_wall_s": 28.86,
        "batch_avg_wall_s_per_course": 7.22,
        "batch_avg_gpu_cost_usd_per_course": 0.0051,
        "batch_cost_per_successful_task_usd": compute_cost_per_successful_task(0.0051, 45 / 64),
        "empirical_64task_batched_56_avg_wall_s": 7.97,
        "empirical_64task_batched_56_cost_per_usable_task_usd": compute_cost_per_successful_task(0.00558, 45 / 64),
        "warm_512_aligned_prefix_cache_hit_pct": 87.6,
        "warm_512_aligned_ttft_s": 0.099,
    },
    "school_40_course_fleet_projections": [
        estimate_fleet_batch_wall_time(courses=40, replicas=1, baseline_warm_replicas=1),
        estimate_fleet_batch_wall_time(courses=40, replicas=4, baseline_warm_replicas=1),
        estimate_fleet_batch_wall_time(courses=40, replicas=8, baseline_warm_replicas=1),
        estimate_fleet_batch_wall_time(courses=40, replicas=16, baseline_warm_replicas=1),
    ],
}


def stream_chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 240.0,
) -> RequestMetrics:
    """Execute one streaming `/v1/chat/completions` request and record TTFT + token usage."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path.rstrip("/") + "/v1/chat/completions"

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    ttft: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    conn: http.client.HTTPConnection | None = None

    try:
        if parsed.scheme == "https":
            conn = http.client.HTTPSConnection(
                host, port, timeout=timeout_s, context=ssl.create_default_context()
            )
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")[:300]
            return RequestMetrics(
                False, resp.status, 0.0, time.perf_counter() - t0, 0, 0, 0, err
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            choices = event.get("choices") or []
            if choices and ttft is None:
                delta = choices[0].get("delta") or {}
                if (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                ):
                    ttft = time.perf_counter() - t0
            usage = event.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(
                    usage.get("completion_tokens") or completion_tokens
                )
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens") or cached_tokens)

        elapsed = time.perf_counter() - t0
        return RequestMetrics(
            True,
            200,
            ttft if ttft is not None else elapsed,
            elapsed,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
        )
    except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError) as exc:
        return RequestMetrics(False, 0, 0.0, time.perf_counter() - t0, 0, 0, 0, str(exc))
    finally:
        if conn is not None:
            conn.close()


def run_concurrency_level(
    *,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    hourly_usd: float,
    min_requests: int = 0,
) -> dict[str, Any]:
    """Run `max(concurrency, min_requests)` SSE requests at `concurrency` workers."""
    total_requests = max(concurrency, min_requests)

    def _one(idx: int) -> RequestMetrics:
        nonce = uuid.uuid4().hex
        prompt = (
            f"[Benchmark request #{idx} nonce={nonce}] "
            "Write a structured multi-unit annual curriculum plan with weekly milestones, "
            "formative checks, and universal design accommodations."
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return stream_chat_completion(base_url, api_key, payload)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(_one, range(total_requests)))
    wall_s = time.perf_counter() - t0

    ok_res = [r for r in results if r.ok]
    out_tokens = sum(r.completion_tokens for r in ok_res)
    in_tokens = sum(r.prompt_tokens for r in ok_res)
    cached = sum(r.cached_tokens for r in ok_res)
    out_tok_s = out_tokens / wall_s if wall_s > 0 else 0.0

    ttft_stats = summarize_latencies([r.ttft_s for r in ok_res], digits=3)
    e2e_stats = summarize_latencies([r.latency_s for r in ok_res], digits=2)

    return {
        "concurrency": concurrency,
        "num_requests": total_requests,
        "succeeded": len(ok_res),
        "failed": len(results) - len(ok_res),
        "wall_s": round(wall_s, 2),
        "output_tok_s": round(out_tok_s, 1),
        "total_tok_s": round((in_tokens + out_tokens) / wall_s, 1) if wall_s > 0 else 0.0,
        "ttft_p50_s": ttft_stats["p50"],
        "ttft_max_s": ttft_stats["max"],
        "ttft_p99_s": ttft_stats["p99"],
        "e2e_p50_s": e2e_stats["p50"],
        "e2e_max_s": e2e_stats["max"],
        "e2e_p99_s": e2e_stats["p99"],
        "prefix_cache_hit_pct": round((cached / in_tokens) * 100.0, 1) if in_tokens > 0 else 0.0,
        "usd_per_1m_output_tokens": (
            compute_usd_per_1m_output_tokens(out_tok_s, hourly_usd) if out_tok_s > 0 else None
        ),
    }


def format_reference_report(ref: dict[str, Any]) -> str:
    cb = ref["cold_boot_profile_seconds"]
    lines = [
        "=== Blackwell Single-GPU vLLM Serving Reference (Measured Production Baseline) ===",
        f"Hardware:    {ref['hardware']} (${ref['hourly_usd_ondemand']:.2f}/hr On-Demand)",
        f"Runtime:     {ref['runtime']}",
        f"Checkpoint:  {ref['model']}",
        f"KV capacity: {ref['physical_fp8_kv_cache_tokens']:,} physical FP8 KV tokens",
        (
            f"Cold boot:   {cb['s3_to_nvme_sync_s']:.1f}s S3->NVMe + {cb['safetensors_load_s']:.1f}s load + "
            f"{cb['compile_and_51_cudagraphs_first_boot_s']:.1f}s compile/CUDA graphs = "
            f"{cb['pod_cold_boot_on_warm_node_s']:.1f}s pod boot (+~{cb['karpenter_ec2_provision_typical_s']:.0f}s Karpenter EC2 = "
            f"~{cb['full_scale_from_zero_s']:.0f}s from zero)"
        ),
        "",
        "1. Uncached single-burst concurrency sweep (enable_thinking=false; median/max reported since n < 100)",
    ]
    for row in ref["concurrency_sweep_0pct_cache"]:
        lines.append(
            f"   c={row['concurrency']:<2d} (n={row['num_requests']:<2d}, {row['avg_input_tokens']}/{row['avg_output_tokens']} tok)  "
            f"out={row['output_tok_s']:>7.1f} tok/s  total={row['total_tok_s']:>7.1f} tok/s  "
            f"TTFT med/max={row['ttft_p50_s']:.3f}s/{row['ttft_max_s']:.3f}s  "
            f"E2E med/max={row['e2e_p50_s']:.2f}s/{row['e2e_max_s']:.2f}s  "
            f"KV={row['peak_kv_cache_pct']:>4.1f}%  ${row['usd_per_1m_output_tokens']:.3f}/1M out"
        )
        lines.append(f"        note: {row['comparability_note']}")

    ch = ref["chained_7call_annual_plan_prefix_cached"]
    lines.extend(
        [
            "",
            "2. Chained 7-call annual curriculum workflow (512-token GatedDeltaNet prefix-aligned; n=64 tasks = 16 courses x 4 variants = 448 calls)",
            (
                f"   Interactive (n=64 sweep): {ch['empirical_64task_isolated_mean_wall_s']:.2f}s mean  (${ch['empirical_64task_isolated_raw_gpu_cost_usd']:.4f} raw -> "
                f"${ch['empirical_64task_isolated_cost_per_usable_task_usd']:.4f} marginal GPU cost/successful 7-call task @ {ch['empirical_64task_448call_usable_pass_rate'] * 100:.2f}% [45/64, 5/16 courses 4/4, cluster 95% CI 56.4%-84.3%]; "
                f"excludes $60.48/day warm-pod fixed floor)"
            ),
            (
                f"   Batch (4-course waves):   {ch['empirical_64task_batched_56_avg_wall_s']:.2f}s/course  "
                f"($0.0056 raw -> ${ch['empirical_64task_batched_56_cost_per_usable_task_usd']:.4f} marginal GPU cost/successful 7-call course; "
                f"prefix-cache probe: {ch['four_course_batch_wall_s']:.2f}s / 4 = {ch['batch_avg_wall_s_per_course']:.2f}s/course)"
            ),
            f"   Warm aligned call:        {ch['warm_512_aligned_prefix_cache_hit_pct']:.1f}% prefix cache hit  |  TTFT={ch['warm_512_aligned_ttft_s'] * 1000:.0f}ms  |  445/448 (99.33%) calls clean EOS",
            "",
            "3. 40-course school onboarding projections (shared work queue: warm fleet vs. 1 warm + cold scale-out)",
        ]
    )
    for proj in ref["school_40_course_fleet_projections"]:
        lines.append(
            f"   {proj['replicas']:>2d}x g7.2xlarge (max {proj['max_courses_on_busiest_replica']:>2d} courses/pod):  "
            f"warm={proj['warm_fleet_wall_s']:>5.1f}s  |  "
            f"warm-node cold-pod={proj['warm_node_cold_pod_wall_s']:>5.1f}s  |  "
            f"Karpenter 0->N={proj['karpenter_scale_from_zero_wall_s']:>5.1f}s"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark vLLM serving throughput, TTFT, comparability, and $/1M tokens."
    )
    parser.add_argument(
        "--reference-report",
        action="store_true",
        help="Print the measured AWS g7.2xlarge Blackwell NVFP4 baseline (no server needed).",
    )
    parser.add_argument("--base-url", default="http://localhost:8080", help="Gateway or vLLM base URL.")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key.")
    parser.add_argument("--model", default="qwen36-nvfp4", help="Served model name.")
    parser.add_argument("--concurrencies", default="1,8,32", help="Comma-separated concurrency levels.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per request.")
    parser.add_argument(
        "--min-requests",
        type=int,
        default=0,
        help="Minimum requests per concurrency level (set >=100 to populate empirical p99).",
    )
    parser.add_argument("--hourly-usd", type=float, default=G7_2XLARGE_HOURLY_USD, help="Instance hourly cost in USD.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.reference_report or not argv:
        if args.json:
            print(json.dumps(REFERENCE_BLACKWELL_G7_2XLARGE, indent=2, sort_keys=True))
        else:
            print(format_reference_report(REFERENCE_BLACKWELL_G7_2XLARGE))
        return 0

    levels = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    sweep = [
        run_concurrency_level(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            concurrency=c,
            max_tokens=args.max_tokens,
            hourly_usd=args.hourly_usd,
            min_requests=args.min_requests,
        )
        for c in levels
    ]
    if args.json:
        print(json.dumps({"sweep": sweep}, indent=2))
    else:
        for row in sweep:
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
