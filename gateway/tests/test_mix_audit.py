"""Unit tests for the pre-training SFT dataset mixture & contamination auditor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import mix_audit  # noqa: E402


def test_v1_failed_profile_trips_all_four_data_composition_blockers():
    report = mix_audit.audit_mixture(mix_audit.PROFILES["v1-failed"])
    assert report["verdict"] == "FAIL"
    assert report["total_rows"] == 55_000
    assert report["shares"]["raw_text"] == round(50_000 / 55_000, 4)
    assert report["shares"]["replay"] == 0.0

    joined = "\n".join(report["blockers"])
    assert "Commercial license blocker" in joined
    assert "Excessive duplication" in joined
    assert "Raw un-templated text" in joined
    assert "Targeted replay share" in joined
    assert "Missing targeted replay coverage" in joined


def test_v2_staged_profile_has_zero_blockers_and_full_replay_coverage():
    report = mix_audit.audit_mixture(mix_audit.PROFILES["v2-staged"])
    assert report["blockers"] == []
    assert report["verdict"] == "PASS_WITH_WARNINGS"  # explicit check-local-terms reminder
    assert report["total_rows"] == 11_700
    assert report["shares"]["raw_text"] == 0.0
    assert abs(report["shares"]["replay"] - (4_200 / 11_700)) < 0.001
    assert abs(report["shares"]["domain"] - (6_700 / 11_700)) < 0.001
    assert report["missing_replay_capabilities"] == []


def test_license_classifier_handles_commercial_blocked_and_unknown():
    assert mix_audit.classify_license("Apache-2.0") == "ALLOWED"
    assert mix_audit.classify_license("cc-by-4.0") == "ALLOWED"
    assert mix_audit.classify_license("CC-BY-NC-4.0") == "BLOCKED"
    assert mix_audit.classify_license("research-only") == "BLOCKED"
    assert mix_audit.classify_license("custom-municipal-terms") == "REVIEW_REQUIRED"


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


def test_cli_json_profiles_and_jsonl_scan(tmp_path, capsys):
    rc = mix_audit.main(["--profile", "v1-failed", "--json"])
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["verdict"] == "FAIL"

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
