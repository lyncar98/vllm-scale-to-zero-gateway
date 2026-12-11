"""Hybrid KV-cache and GPU instance sizing math against the measured baseline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import size_kv_cache  # noqa: E402


def test_qwen36_architecture_separates_full_attention_kv_from_deltanet_recurrent_state():
    model = size_kv_cache.MODELS["qwen3.6-35b-a3b-fp8"]
    # 10 full-attention layers * 2 (K,V) * 2 KV heads * 256 head_dim * 2 bytes = 20,480 bytes (20 KiB/token)
    assert model.full_attention_kv_bytes_per_token == 20 * 1024
    # 30 Gated DeltaNet layers * (2 MiB recurrent + 48 KiB conv) = 61.41 MiB per active sequence
    assert round(model.deltanet_state_bytes_per_sequence / (1024**2), 2) == 61.41


def test_qwen3_8b_reference_matches_dense_formula():
    model = size_kv_cache.MODELS["qwen3-8b-bf16"]
    # 36 layers * 2 (K,V) * 8 KV heads * 128 head_dim * 2 bytes = 144 KiB/token
    assert model.full_attention_kv_bytes_per_token == 144 * 1024
    assert model.deltanet_state_bytes_per_sequence == 0


def test_physical_44_99_gib_l40s_yields_66544_modeled_tokens_and_fits_per_invocation_target():
    report = size_kv_cache.build_sizing_report()
    assert report["baseline"]["tool_call_run_rate"] == 0.818
    assert report["baseline"]["peak_run_input_tokens"] == 47_305
    assert report["sizing"]["l40s_vram_gib"] == 44.99
    assert report["sizing"]["per_invocation_segmented_target"] == 49_152
    assert report["sizing"]["cumulative_heuristic_target"] == 98_304
    assert report["sizing"]["qwen_complex_task_recommended_target"] == 131_072
    assert report["sizing"]["target_max_model_len"] == 49_152
    assert report["sizing"]["recommended_instance"] == "g6e.2xlarge"

    by_name = {inst["instance"]: inst for inst in report["instances"]}
    assert not by_name["g5.xlarge"]["fits"]

    l40s = by_name["g6e.2xlarge"]
    assert l40s["usable_vram_gib"] == 42.74
    assert l40s["paged_kv_pool_gib"] == 4.51
    assert l40s["modeled_kv_token_capacity"] == 66_544
    assert l40s["fits"] is True
    assert l40s["fits_per_invocation_target"] is True
    # Under 44.99 GiB physical L40S memory, the 98,304 cumulative-run heuristic
    # and Qwen's 131,072 complex-task recommendation do NOT fit on 1x L40S.
    assert l40s["fits_cumulative_heuristic"] is False
    assert l40s["fits_qwen_128k_recommendation"] is False


def test_cumulative_2x_heuristic_98304_does_not_fit_single_44_99_gib_l40s():
    report = size_kv_cache.build_sizing_report(sizing_mode="cumulative-2x")
    assert report["sizing"]["target_max_model_len"] == 98_304
    by_name = {inst["instance"]: inst for inst in report["instances"]}
    assert not by_name["g6e.2xlarge"]["fits"]
    assert by_name["g6e.12xlarge"]["fits"]
    assert report["sizing"]["recommended_instance"] == "g6e.12xlarge"


def test_unadjusted_48_gib_nominal_input_reproduces_108k_comparison():
    report = size_kv_cache.build_sizing_report(
        l40s_vram_gib=48.0,
        sizing_mode="cumulative-2x",
    )
    by_name = {inst["instance"]: inst for inst in report["instances"]}
    l40s = by_name["g6e.2xlarge"]
    assert l40s["usable_vram_gib"] == 45.60
    assert l40s["total_cache_pool_gib"] == 8.33
    assert l40s["paged_kv_pool_gib"] == 7.37
    assert l40s["modeled_kv_token_capacity"] in (108_752, 108_768)
    assert l40s["fits"] is True


def test_omitting_language_model_only_or_leaving_default_256_seqs_breaks_single_l40s():
    with_vision = size_kv_cache.build_sizing_report(language_model_only=False)
    by_name_vision = {inst["instance"]: inst for inst in with_vision["instances"]}
    assert not by_name_vision["g6e.2xlarge"]["fits"]

    high_seqs = size_kv_cache.build_sizing_report(
        baseline=size_kv_cache.WorkloadBaseline(target_concurrency=256),
    )
    by_name_seqs = {inst["instance"]: inst for inst in high_seqs["instances"]}
    assert not by_name_seqs["g6e.2xlarge"]["fits"]


def test_bf16_checkpoint_does_not_fit_single_l40s():
    bf16_report = size_kv_cache.build_sizing_report(model_key="qwen3.6-35b-a3b-bf16")
    by_name = {inst["instance"]: inst for inst in bf16_report["instances"]}
    assert not by_name["g5.xlarge"]["fits"]
    assert not by_name["g6e.2xlarge"]["fits"]
    assert by_name["g6e.12xlarge"]["fits"]


def test_cli_json_output_is_valid(capsys):
    rc = size_kv_cache.main(["--json", "--concurrency", "16"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["sizing"]["recommended_instance"] == "g6e.2xlarge"
    assert doc["sizing"]["target_max_model_len"] == 49_152
    assert "--tool-call-parser qwen3_coder" in doc["sizing"]["vllm_flags"]


def test_nvfp4_model_on_blackwell_g7_2xlarge_reconciles_187k_physical_fp8_kv_tokens():
    report = size_kv_cache.build_sizing_report(
        model_key="qwen3.6-35b-a3b-nvfp4",
        baseline=size_kv_cache.WorkloadBaseline(target_concurrency=32),
        gpu_memory_utilization=0.90,
        sizing_mode="qwen-128k",
    )
    assert report["sizing"]["recommended_instance"] == "g7.2xlarge"
    by_name = {inst["instance"]: inst for inst in report["instances"]}
    g7 = by_name["g7.2xlarge"]
    assert g7["fits"] is True
    assert g7["fits_per_invocation_target"] is True
    assert g7["fits_cumulative_heuristic"] is True
    assert g7["fits_qwen_128k_recommendation"] is True
    assert 187_000 <= g7["modeled_kv_token_capacity"] <= 188_500


def test_hybrid_deltanet_512_token_prefix_cache_checkpoint_alignment(capsys):
    short_sys = size_kv_cache.plan_hybrid_prefix_cache_alignment(115)
    assert short_sys["will_hit_cache"] is False
    assert short_sys["cacheable_prefix_tokens"] == 0
    assert short_sys["tokens_to_next_boundary"] == 397

    chained_unit = size_kv_cache.plan_hybrid_prefix_cache_alignment(2_483)
    assert chained_unit["will_hit_cache"] is True
    assert chained_unit["cacheable_prefix_tokens"] == 2_048
    assert round(chained_unit["theoretical_max_prefix_hit_rate"] * 100, 1) == 82.5

    rc = size_kv_cache.main(["--prefix-tokens", "2048", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["cacheable_prefix_tokens"] == 2_048
    assert out["tokens_to_next_boundary"] == 0

