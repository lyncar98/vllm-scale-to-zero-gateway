"""Unit tests for the sanitized Lautum SFT audit, paired eval scorer, and release-gate kit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

import lautum_eval_kit as kit  # noqa: E402


def test_audit_sft_passes_clean_chatml_with_dict_tool_args(tmp_path: Path):
    train = tmp_path / "train.jsonl"
    rows = [
        {
            "source": "domain_qa",
            "text": "<|im_start|>user\nExplain osmosis.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\nOsmosis is solvent diffusion.<|im_end|>",
            "messages": [
                {"role": "user", "content": "Explain osmosis."},
                {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "lookup", "arguments": {"topic": "osmosis"}}}],
                },
            ],
        }
    ]
    train.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    res = kit.audit_sft_jsonl(train, eval_prompts=["Write a completely unrelated haiku about autumn leaves in Kyoto."])
    assert res["passed"] is True
    assert res["chatml_rate"] == 1.0
    assert res["stringified_tool_args_rows"] == 0
    assert res["contaminated_rows"] == 0


def test_audit_sft_blocks_stringified_tool_args_and_missing_chatml(tmp_path: Path):
    train = tmp_path / "bad.jsonl"
    rows = [
        {
            "source": "tools",
            "text": "plain text without chatml markers <think>unclosed",
            "messages": [
                {
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "lookup", "arguments": '{"topic": "x"}'}}],
                }
            ],
        }
    ]
    train.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")

    res = kit.audit_sft_jsonl(train)
    assert res["passed"] is False
    assert res["chatml_rows"] == 0
    assert res["unbalanced_think_rows"] == 1
    assert res["stringified_tool_args_rows"] == 1
    assert len(res["blocking_reasons"]) == 3


def test_score_paired_outputs_computes_exact_mcnemar_and_json_checks():
    payload = {
        "base": [
            {"id": f"i{k}", "suite_id": "builtin:structured_json", "hit_eos": k < 2, "output_text": '{"ok": true}', "raw_output_text": '{"ok": true}'}
            for k in range(8)
        ],
        "finetuned": [
            {"id": f"i{k}", "suite_id": "builtin:structured_json", "hit_eos": True, "output_text": '{"ok": true}', "raw_output_text": "<think></think>{\"ok\": true}"}
            for k in range(8)
        ],
    }
    res = kit.score_paired_outputs(payload)
    assert res["n_paired"] == 8
    assert res["eos"]["base_passed"] == 2
    assert res["eos"]["candidate_passed"] == 8
    assert res["eos"]["base_only"] == 0
    assert res["eos"]["candidate_only"] == 6
    assert math.isclose(res["eos"]["mcnemar_p"], 0.03125, rel_tol=1e-9)
    assert res["think_balance"]["candidate_rate"] == 1.0
    assert res["json_tool"]["candidate_rate"] == 1.0


def test_evaluate_release_gates_passes_and_blocks_correctly():
    parity = {
        "passed": True,
        "forward_parity": {"mean_cosine_similarity": 0.999004},
        "variants": [{"format": "fp8", "payload_problems": []}],
    }
    prepub = {
        "tier5_decontamination": {"passed": True, "contaminated_eval_rows": 0},
        "tier5_memorization_probe": {"passed": True, "personal_pii_regurgitations": 0},
    }
    paired = {
        "eos": {"candidate_rate": 0.942},
        "think_balance": {"candidate_rate": 1.0},
    }

    ok = kit.evaluate_release_gates(parity_report=parity, prepublish_report=prepub, paired_summary=paired)
    assert ok["ready_to_publish"] is True

    bad = kit.evaluate_release_gates(
        parity_report=parity,
        prepublish_report=prepub,
        paired_summary={"eos": {"candidate_rate": 0.25}, "think_balance": {"candidate_rate": 0.5}},
    )
    assert bad["ready_to_publish"] is False
    assert len(bad["blocking_reasons"]) == 2


def test_cli_score_paired_roundtrip(tmp_path: Path, capsys):
    inp = tmp_path / "paired.json"
    inp.write_text(
        json.dumps(
            {
                "base": [{"id": "1", "suite_id": "s1", "hit_eos": False, "output_text": "hi"}],
                "finetuned": [{"id": "1", "suite_id": "s1", "hit_eos": True, "output_text": "hi"}],
            }
        ),
        encoding="utf-8",
    )
    rc = kit.main(["score-paired", "--input-json", str(inp)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["eos"]["candidate_passed"] == 1
