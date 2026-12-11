"""Unit tests for the stdlib OpenAI-compatible vLLM serving benchmark CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import benchmark_vllm_serving as bvs  # noqa: E402


def test_percentile_and_unit_economics_math():
    assert bvs.percentile([10.0, 20.0, 30.0], 50) == 20.0
    assert bvs.percentile([], 50) == 0.0
    # 1,300.5 tok/s on $2.52/hr g7.2xlarge = $0.538 / 1M output tokens
    assert bvs.compute_usd_per_1m_output_tokens(1300.5, 2.52) == 0.538
    assert bvs.compute_usd_per_1m_output_tokens(190.5, 2.52) == 3.675
    # End-to-end 7-call task pass rate vs single-call per-item pass rate:
    # - Empirical 45/64 = 70.3125% across all 7 calls -> $0.0103 / (45/64) = $0.0146 ($0.0147 on 0.01034)
    #   and $0.00914 / (45/64) = $0.0130 on the 8 isolated 7-call tasks; $0.0051 / (45/64) = $0.0073 batched
    assert bvs.compute_cost_per_successful_task(0.0103, 45 / 64) == 0.0146
    assert bvs.compute_cost_per_successful_task(0.00914, 45 / 64) == 0.0130
    assert bvs.compute_cost_per_successful_task(0.0051, 45 / 64) == 0.0073
    # - Naive independent 7-call product: 0.9097^7 = 51.56% ((282/310)^7 = 51.55%) -> $0.0103 / 0.5156 = $0.0200
    assert bvs.compute_compound_task_pass_rate([0.9097] * 7) == 0.5156
    assert bvs.compute_compound_task_pass_rate([282 / 310] * 7) == 0.5155
    assert bvs.compute_compound_task_pass_rate([63 / 64] + [356 / 384] * 6) == 0.6250
    assert bvs.compute_cost_per_successful_task(0.0103, 0.5156) == 0.0200


def test_summarize_latencies_suppresses_p99_below_100_samples():
    one = bvs.summarize_latencies([0.154])
    assert one == {"n": 1, "p50": 0.154, "max": 0.154, "p99": None}

    eight = bvs.summarize_latencies([0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.90, 1.112])
    assert eight["n"] == 8
    assert eight["p99"] is None
    assert eight["max"] == 1.112

    hundred = bvs.summarize_latencies([float(i) for i in range(1, 101)], digits=2)
    assert hundred["n"] == 100
    assert hundred["p99"] == 99.01


def test_baseline_comparability_flags_cross_checkpoint_and_halved_output_length():
    # c=32: same input/output shape, but different checkpoint + prefix-caching flag
    c32_audit = bvs.audit_baseline_comparability(
        {
            "checkpoint": "ChatLPO/qwen36-chile-sft-v3-nvfp4",
            "prefix_caching_enabled": True,
            "avg_input_tokens": 2579,
            "avg_output_tokens": 2500,
            "output_tok_s": 1300.5,
        },
        {
            "checkpoint": "nvidia/Qwen3.6-35B-A3B-NVFP4",
            "prefix_caching_enabled": False,
            "avg_input_tokens": 2500,
            "avg_output_tokens": 2500,
            "output_tok_s": 1336.2,
        },
    )
    assert c32_audit["strictly_comparable"] is False
    assert c32_audit["shape_matched"] is True
    assert c32_audit["output_tok_s_ratio_pct"] == 97.3
    assert any("checkpoint_differs" in c for c in c32_audit["confounders"])
    assert any("prefix_caching_flag_differs" in c for c in c32_audit["confounders"])

    # c=64: 1,250 output tokens vs 2,500 reference -> suppress misleading "92.9% parity"
    c64_audit = bvs.audit_baseline_comparability(
        {
            "checkpoint": "ChatLPO/qwen36-chile-sft-v3-nvfp4",
            "avg_input_tokens": 2579,
            "avg_output_tokens": 1250,
            "output_tok_s": 1240.8,
        },
        {
            "checkpoint": "nvidia/Qwen3.6-35B-A3B-NVFP4",
            "avg_input_tokens": 2500,
            "avg_output_tokens": 2500,
            "output_tok_s": 1335.0,
        },
    )
    assert c64_audit["strictly_comparable"] is False
    assert c64_audit["shape_matched"] is False
    assert c64_audit["output_tok_s_ratio_pct"] is None
    assert any("output_length_mismatch" in c for c in c64_audit["confounders"])


def test_fleet_batch_wall_time_models_shared_queue_warm_pod_drain_during_cold_boot():
    assert bvs.POD_COLD_BOOT_WARM_NODE_S == 193.0

    # 1 warm pod baseline: 40 courses = 10 x 4-course waves = 288.6s
    one_pod = bvs.estimate_fleet_batch_wall_time(
        courses=40, replicas=1, sticky_prefix_routing=True, baseline_warm_replicas=1
    )
    assert one_pod["warm_fleet_wall_s"] == 288.6
    assert one_pod["karpenter_scale_from_zero_wall_s"] == 288.6

    # 40 courses across 16 replicas (1 already warm + 15 cold):
    # - Warm fleet: ceil(40/16) = 3 courses on busiest pod -> 24.1s (> 18s naive linear)
    # - Warm EC2 / cold pod (193s): warm pod 1 drains 7 four-course waves (28 courses, wave #7 ends 202.0s),
    #   leaving 12 courses for 15 newly ready pods at t=193s (1 course/pod = 14.65s -> 207.7s < 288.6s!)
    # - Karpenter from zero (283s): warm pod 1 claims its 10th wave at t=259.7s < 283s (0 unclaimed courses),
    #   finishing at 288.6s — essentially a tie with 1 pod (reactive scale-out buys ~0s on one school batch).
    warm_sticky_16 = bvs.estimate_fleet_batch_wall_time(
        courses=40, replicas=16, sticky_prefix_routing=True, baseline_warm_replicas=1
    )
    assert warm_sticky_16["max_courses_on_busiest_replica"] == 3
    assert warm_sticky_16["warm_fleet_wall_s"] == 24.1
    assert warm_sticky_16["unclaimed_courses_at_warm_node_boot"] == 12
    assert warm_sticky_16["warm_node_cold_pod_wall_s"] == 207.7
    assert warm_sticky_16["warm_node_cold_pod_wall_s"] < one_pod["warm_fleet_wall_s"]
    assert warm_sticky_16["unclaimed_courses_at_karpenter_boot"] == 0
    assert warm_sticky_16["karpenter_scale_from_zero_wall_s"] == 288.6

    # True 0-warm-replica cold start still pays full boot + warm fleet time
    zero_warm_16 = bvs.estimate_fleet_batch_wall_time(
        courses=40, replicas=16, sticky_prefix_routing=True, baseline_warm_replicas=0
    )
    assert zero_warm_16["warm_node_cold_pod_wall_s"] == 217.1
    assert zero_warm_16["karpenter_scale_from_zero_wall_s"] == 307.1

    # Without sticky prefix routing, cross-pod round-robin loses intra-course KV reuse
    unpinned_16 = bvs.estimate_fleet_batch_wall_time(
        courses=40, replicas=16, sticky_prefix_routing=False, baseline_warm_replicas=16
    )
    assert unpinned_16["warm_fleet_wall_s"] > warm_sticky_16["warm_fleet_wall_s"]
    assert unpinned_16["warm_node_cold_pod_wall_s"] == unpinned_16["warm_fleet_wall_s"]


def test_reference_report_cli_outputs_measured_blackwell_baseline(capsys):
    rc = bvs.main(["--reference-report", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["physical_fp8_kv_cache_tokens"] == 187_785
    assert doc["cold_boot_profile_seconds"]["pod_cold_boot_on_warm_node_s"] == 193.0
    c32 = [r for r in doc["concurrency_sweep_0pct_cache"] if r["concurrency"] == 32][0]
    assert c32["output_tok_s"] == 1300.5
    assert c32["usd_per_1m_output_tokens"] == 0.538
    assert c32["ttft_p99_s"] is None  # n=32 < 100
    assert doc["chained_7call_annual_plan_prefix_cached"]["empirical_64task_448call_usable_pass_rate"] == 0.7031

    # Also verify plain-text report (both `--reference-report` and default zero-arg invocation)
    rc_txt = bvs.main(["--reference-report"])
    assert rc_txt == 0
    txt = capsys.readouterr().out
    assert "marginal GPU cost/successful 7-call task @ 70.31%" in txt

    rc_noarg = bvs.main([])
    assert rc_noarg == 0
    assert "Blackwell Single-GPU vLLM Serving Reference" in capsys.readouterr().out
