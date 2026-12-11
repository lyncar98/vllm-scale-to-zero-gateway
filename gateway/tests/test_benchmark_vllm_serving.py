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


def test_reference_report_cli_outputs_measured_blackwell_baseline(capsys):
    rc = bvs.main(["--reference-report", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["physical_fp8_kv_cache_tokens"] == 187_785
    c32 = [r for r in doc["concurrency_sweep_0pct_cache"] if r["concurrency"] == 32][0]
    assert c32["output_tok_s"] == 1300.5
    assert c32["usd_per_1m_output_tokens"] == 0.538
