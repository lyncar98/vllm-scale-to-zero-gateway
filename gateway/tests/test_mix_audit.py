"""Unit tests for the SFT mixture, stratum-coverage, DPO pair quality, and contamination auditor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import mix_audit  # noqa: E402


def test_v1_poc_profile_flags_100_percent_off_template_duplication_and_missing_replay():
    report = mix_audit.audit_mixture(mix_audit.PROFILES["v1-poc"])
    assert report["verdict"] == "FAIL"
    assert report["total_rows"] == 55_000
    # Both the 50k raw corpus and 5k plain-markdown TravelPlanner rows bypassed the chat template.
    assert report["shares"]["off_template"] == 1.0
    assert report["shares"]["replay"] == 0.0

    joined_blockers = "\n".join(report["blockers"])
    assert "Excessive duplication" in joined_blockers
    assert "Off-template rows make up 100.0%" in joined_blockers
    assert "Targeted replay share" in joined_blockers
    # Mixed open-access license is a review warning, not a CC-BY-NC commercial block.
    assert "Commercial license blocker" not in joined_blockers
    assert any("License / redistribution review" in w for w in report["warnings"])


def test_v2_domain_profile_passes_with_zero_off_template_and_balanced_replay():
    report = mix_audit.audit_mixture(mix_audit.PROFILES["v2-domain"])
    assert report["verdict"] == "PASS"
    assert report["blockers"] == []
    assert report["total_rows"] == 12_000
    assert report["shares"]["off_template"] == 0.0
    assert abs(report["shares"]["domain"] - (8_200 / 12_000)) < 0.001
    assert abs(report["shares"]["replay"] - (3_800 / 12_000)) < 0.001
    assert report["missing_replay_capabilities"] == []


def test_stratum_coverage_catches_alphabetical_sql_limit_truncation():
    truncated = [
        mix_audit.MixBlock(
            name="spiral_truncated_a_to_e",
            rows=1_000,
            unique_source_items=1_000,
            role="domain",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            covered_strata=41,
            total_expected_strata=109,
        ),
        mix_audit.MixBlock(
            name="replay_json",
            rows=200,
            unique_source_items=200,
            role="replay",
            format_type="tool_protocol",
            license_id="self-distilled-base",
            replay_capability="json_tool_calls",
        ),
        mix_audit.MixBlock(
            name="replay_fmt",
            rows=200,
            unique_source_items=200,
            role="replay",
            format_type="chat_templated",
            license_id="self-distilled-base",
            replay_capability="strict_format",
        ),
        mix_audit.MixBlock(
            name="replay_abs",
            rows=200,
            unique_source_items=200,
            role="replay",
            format_type="chat_templated",
            license_id="self-distilled-base",
            replay_capability="abstention_safety",
        ),
    ]
    report = mix_audit.audit_mixture(truncated)
    assert report["verdict"] == "FAIL"
    assert any("Truncated stratum coverage" in b for b in report["blockers"])


def test_audit_dpo_pairs_catches_length_hacking_and_repeated_stub_negatives():
    # Mirrors the real bug caught before training: chosen ~1,278 chars vs rejected ~373 chars
    # across only a handful of unique boilerplate stubs.
    stub_pairs = [
        {
            "prompt": f"Plan unit {i}",
            "chosen": "A" * 1280,
            "rejected": f"Stub {i % 3}: " + ("B" * 360),
        }
        for i in range(50)
    ]
    bad = mix_audit.audit_dpo_pairs(stub_pairs)
    assert bad["verdict"] == "FAIL"
    assert bad["median_rejected_to_chosen_ratio"] < 0.35
    assert bad["unique_rejected_count"] == 3
    assert any("Length-hacking risk" in b for b in bad["blockers"])
    assert any("Low rejected diversity" in b for b in bad["blockers"])

    # Length-matched, diverse hard negatives pass cleanly.
    good_pairs = [
        {
            "prompt": f"Plan unit {i}",
            "chosen": f"Grounded plan {i}: " + ("C" * 900),
            "rejected": f"Cross-regime hard negative {i}: " + ("D" * 880),
        }
        for i in range(50)
    ]
    good = mix_audit.audit_dpo_pairs(good_pairs)
    assert good["verdict"] == "PASS"
    assert good["blockers"] == []


def test_license_classifier_handles_commercial_blocked_and_review():
    assert mix_audit.classify_license("Apache-2.0") == "ALLOWED"
    assert mix_audit.classify_license("cc-by-4.0") == "ALLOWED"
    assert mix_audit.classify_license("CC-BY-NC-4.0") == "BLOCKED"
    assert mix_audit.classify_license("research-only") == "BLOCKED"
    assert mix_audit.classify_license("mixed-open-apache-cc0-odc-by-cenia-1b") == "REVIEW_REQUIRED"


def test_scan_jsonl_contamination_catches_duplicates_and_13gram_overlap():
    shared_clause = (
        "plan a ten week third grade mathematics sequence covering fractions "
        "and measurement with weekly formative checkpoints"
    )
    train_rows = [
        {"messages": [{"role": "user", "content": f"Please {shared_clause} for rural schools."}]},
        {"messages": [{"role": "user", "content": f"Please {shared_clause} for rural schools."}]},
        {"messages": [{"role": "user", "content": "Completely distinct prompt about history."}]},
    ]
    eval_rows = [
        {"messages": [{"role": "user", "content": f"Teacher asks: {shared_clause} in Santiago."}]},
        {"messages": [{"role": "user", "content": "Unseen geography curriculum objective query."}]},
    ]
    scan = mix_audit.scan_jsonl_contamination(train_rows, eval_rows, ngram_size=13)
    assert scan["train_rows"] == 3
    assert scan["unique_train_rows"] == 2
    assert scan["exact_train_duplicates"] == 1
    assert scan["contaminated_eval_count"] == 1
    assert scan["contaminated_eval_indices"] == [0]
    assert scan["contamination_rate"] == 0.5


def test_cli_json_profiles_dpo_and_jsonl_scan(tmp_path, capsys):
    rc = mix_audit.main(["--profile", "v1-poc", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "FAIL"
    assert doc["shares"]["off_template"] == 1.0

    dpo_p = tmp_path / "dpo.jsonl"
    dpo_p.write_text(
        "\n".join(
            json.dumps({"chosen": f"c{i} " + "x" * 400, "rejected": f"r{i} " + "y" * 390})
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )
    rc_dpo = mix_audit.main(["--dpo-jsonl", str(dpo_p), "--json"])
    assert rc_dpo == 0
    dpo_doc = json.loads(capsys.readouterr().out)
    assert dpo_doc["verdict"] == "PASS"

    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text('{"prompt": "unique training prompt one"}\n', encoding="utf-8")
    eval_p.write_text('{"prompt": "clean held out evaluation prompt"}\n', encoding="utf-8")

    rc2 = mix_audit.main(
        ["--train-jsonl", str(train_p), "--eval-jsonl", str(eval_p), "--json"]
    )
    assert rc2 == 0
    scan = json.loads(capsys.readouterr().out)
    assert scan["contaminated_eval_count"] == 0
