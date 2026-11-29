"""Unit tests for paired evaluation statistics, exact McNemar bounds, and structural gates."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import eval_gate  # noqa: E402


def test_wilson_ci_matches_v1_five_of_eight_interval():
    low, high = eval_gate.wilson_ci(5, 8)
    assert round(low * 100, 1) == 30.6
    assert round(high * 100, 1) == 86.3


def test_exact_mcnemar_matches_v1_discordant_pairs():
    # 8/8 -> 5/8 (3 discordant)
    assert math.isclose(eval_gate.exact_mcnemar_pvalue(0, 3), 0.25, rel_tol=1e-9)
    # 7/8 -> 5/8 (2 discordant)
    assert math.isclose(eval_gate.exact_mcnemar_pvalue(0, 2), 0.50, rel_tol=1e-9)
    # 6/6 -> 2/6 (4 discordant)
    assert math.isclose(eval_gate.exact_mcnemar_pvalue(0, 4), 0.125, rel_tol=1e-9)
    # 6/6 -> 0/6 (6 discordant -> smallest p<0.05)
    assert math.isclose(eval_gate.exact_mcnemar_pvalue(0, 6), 0.03125, rel_tol=1e-9)
    # 5 flips -> p = 0.0625 (> 0.05)
    assert math.isclose(eval_gate.exact_mcnemar_pvalue(0, 5), 0.0625, rel_tol=1e-9)
    # Zero discordant items -> p = 1.0
    assert eval_gate.exact_mcnemar_pvalue(0, 0) == 1.0


def test_exact_mcnemar_min_flips_and_min_shift():
    assert eval_gate.exact_mcnemar_min_flips(alpha=0.05) == 6
    assert eval_gate.exact_mcnemar_min_shift(5, alpha=0.05) is None
    assert eval_gate.exact_mcnemar_min_shift(6, alpha=0.05) == 1.0
    assert eval_gate.exact_mcnemar_min_shift(8, alpha=0.05) == 0.75


def test_exact_binomial_lower_tail_for_eos_smoke_alarm():
    # 1 clean EOS out of 4 prompts vs near-deterministic p0=0.98 invariant
    p = eval_gate.exact_binomial_lower_tail_pvalue(1, 4, 0.98)
    assert p < 5e-5
    # 4/4 clean stops passes with p = 1.0
    assert math.isclose(eval_gate.exact_binomial_lower_tail_pvalue(4, 4, 0.98), 1.0, rel_tol=1e-9)


def test_required_paired_sample_size_matches_miller_targets():
    n_10pt = eval_gate.required_paired_sample_size(0.10, 0.20)
    assert 149 <= n_10pt <= 150

    n_5pt_low = eval_gate.required_paired_sample_size(0.05, 0.10)
    n_5pt_high = eval_gate.required_paired_sample_size(0.05, 0.20)
    assert 306 <= n_5pt_low <= 307
    assert 619 <= n_5pt_high <= 621

    mde_back = eval_gate.minimum_detectable_effect(n_10pt, 0.20)
    assert abs(mde_back - 0.10) < 0.002


def test_clustering_inflates_required_sample_size_quadratically():
    n_unclustered = eval_gate.required_paired_sample_size(0.10, 0.20, cluster_inflation=1.0)
    n_clustered = eval_gate.required_paired_sample_size(0.10, 0.20, cluster_inflation=2.0)
    assert abs(n_clustered / n_unclustered - 4.0) < 0.05


def test_v1_published_audit_flags_underpowered_probes_and_blocks_on_structural_smoke():
    gate = eval_gate.evaluate_release_gate(
        eval_gate.V1_PUBLISHED_SUITES,
        structural=eval_gate.V1_PUBLISHED_STRUCTURAL,
    )
    assert gate["decision"] == "STOP_AND_RETHINK_RECIPE"
    assert gate["structural_breached"] is True
    assert gate["target_ci_excludes_zero"] is False
    # Underpowered n=6/n=8 comparative probes should NOT falsely trigger a statistical
    # guardrail breach when their drops (-37.5/-66.7 pts) are below the exact p<0.05 floor (75/100 pts).
    assert gate["guardrail_breached"] is False

    by_name = {s["name"]: s for s in gate["suites"]}
    assert by_name["tool_schema_unguided_v1"]["exact_min_sig_shift"] == 0.75
    assert by_name["strict_format_ifeval_v1"]["exact_min_sig_shift"] == 1.0
    for name in (
        "tool_schema_unguided_v1",
        "safety_abstention_redteam_v1",
        "strict_format_ifeval_v1",
    ):
        assert by_name[name]["mcnemar_exact_p"] > 0.05
        assert by_name[name]["interpretation"] == "directional_signal_underpowered"

    assert gate["structural"]["eos_exact_binomial_p_vs_min"] < 5e-5
    assert any("eos_clean_rate=0.25" in msg for msg in gate["stop_triggers"])
    assert any("think_tag_balanced_rate=0.50" in msg for msg in gate["stop_triggers"])


def test_release_gate_adopts_powered_gain_with_intact_structural_and_guardrails():
    suites = [
        eval_gate.PairedSuiteInput(
            name="domain_dev",
            role="target",
            n=200,
            n11=110,
            n10=6,
            n01=34,
            n00=50,
        ),
        eval_gate.PairedSuiteInput(
            name="json_tool_guardrail",
            role="guardrail",
            n=160,
            n11=148,
            n10=4,
            n01=2,
            n00=6,
        ),
    ]
    structural = eval_gate.StructuralMetrics(
        eos_clean_rate=1.0,
        eos_clean_n=150,
        think_tag_balanced_rate=1.0,
        think_tag_balanced_n=150,
        fp8_cosine_sim=0.9994,
    )
    gate = eval_gate.evaluate_release_gate(
        suites,
        structural=structural,
        dev_score=0.72,
        hidden_score=0.69,
    )
    assert gate["decision"] == "ADOPT_CANDIDATE"
    assert gate["structural_breached"] is False
    assert gate["target_ci_excludes_zero"] is True
    assert gate["guardrail_breached"] is False
    assert gate["dev_hidden_gap"] == 0.03


def test_release_gate_blocks_on_bad_eos_even_when_domain_scores_pass():
    suites = [
        eval_gate.PairedSuiteInput(
            name="domain_dev",
            role="target",
            n=200,
            n11=110,
            n10=4,
            n01=36,
            n00=50,
        ),
    ]
    bad_eos = eval_gate.StructuralMetrics(
        eos_clean_rate=0.90,
        eos_clean_n=150,
        think_tag_balanced_rate=1.0,
    )
    gate = eval_gate.evaluate_release_gate(suites, structural=bad_eos)
    assert gate["decision"] == "STOP_AND_RETHINK_RECIPE"
    assert gate["structural_breached"] is True


def test_release_gate_stops_on_goodhart_gap_ci_or_two_null_iterations():
    passing_suites = [
        eval_gate.PairedSuiteInput(
            name="domain_dev",
            role="target",
            n=200,
            n11=110,
            n10=5,
            n01=35,
            n00=50,
        ),
    ]
    # A 6-pt gap at n_dev=125 vs n_hidden=300 has SE ~4.7 pts (95% CI includes 0) -> no false alarm.
    noisy_gap = eval_gate.evaluate_release_gate(
        passing_suites,
        dev_score=0.76,
        hidden_score=0.70,
        dev_n=125,
        hidden_n=300,
    )
    assert noisy_gap["decision"] == "ADOPT_CANDIDATE"
    assert noisy_gap["dev_hidden_gap_ci"][0] < 0.0

    # A 12-pt gap at n_dev=125 vs n_hidden=300 excludes 0 -> triggers Goodhart stop.
    goodhart = eval_gate.evaluate_release_gate(
        passing_suites,
        dev_score=0.82,
        hidden_score=0.70,
        dev_n=125,
        hidden_n=300,
    )
    assert goodhart["decision"] == "STOP_AND_RETHINK_RECIPE"
    assert goodhart["dev_hidden_gap_ci"][0] > 0.0
    assert any("Goodhart" in t for t in goodhart["stop_triggers"])

    stalled = eval_gate.evaluate_release_gate(
        passing_suites,
        consecutive_null_iterations=2,
    )
    assert stalled["decision"] == "STOP_AND_RETHINK_RECIPE"


def test_cli_json_and_results_file(tmp_path, capsys):
    rc = eval_gate.main(["--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["gate"]["decision"] == "STOP_AND_RETHINK_RECIPE"
    assert doc["gate"]["structural"]["eos_clean_rate"] == 0.25
    assert doc["gate"]["structural"]["eos_clean_n"] == 4
    assert len(doc["power_table"]) >= 4

    rc2 = eval_gate.main(["--plan-mde", "0.10", "--discordant-rate", "0.20", "--json"])
    assert rc2 == 0
    plan = json.loads(capsys.readouterr().out)
    assert 149 <= plan["required_paired_items"] <= 150

    payload = {
        "dev_score": 0.74,
        "hidden_score": 0.72,
        "structural": {
            "eos_clean_rate": 0.99,
            "eos_clean_n": 150,
            "think_tag_balanced_rate": 1.0,
            "think_tag_balanced_n": 150,
            "fp8_cosine_sim": 0.9992,
        },
        "suites": [
            {
                "name": "domain_target",
                "role": "target",
                "n": 180,
                "n11": 100,
                "n10": 4,
                "n01": 28,
                "n00": 48,
            }
        ],
    }
    results_path = tmp_path / "paired.json"
    results_path.write_text(json.dumps(payload), encoding="utf-8")
    rc3 = eval_gate.main(["--results-file", str(results_path), "--json"])
    assert rc3 == 0
    custom = json.loads(capsys.readouterr().out)
    assert custom["gate"]["decision"] == "ADOPT_CANDIDATE"
