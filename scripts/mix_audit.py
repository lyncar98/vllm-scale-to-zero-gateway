"""Pre-training SFT dataset mixture, license, duplication, and contamination auditor.

Why this script exists:
  Our first Qwen3.6-35B-A3B QLoRA run (ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora)
  improved domain planning (+13.2 pts) and budget arithmetic (+12.5 pts), but
  suffered format and tool-call alignment erosion. Post-mortem analysis showed
  the failure was driven primarily by data composition, not optimizer tuning:
    1. 90.9% of gradient steps (50,000 / 55,000 rows) were raw, un-templated
       documents rather than chat-templated assistant turns.
    2. Those 50,000 rows came from a research-only corpus whose majority
       non-commercial license blocks commercial model deployment.
    3. The remaining 5,000 rows repeated just 45 unique plans (~111x each),
       pushing training into the repeated-data memorization regime.
    4. 0% of the mixture replayed tool-calling, strict formatting, or
       bidirectional abstention / prompt-injection defense.

  This stdlib-only utility audits a dataset mixture manifest BEFORE spending GPU
  hours, and optionally runs exact-duplicate and n-gram contamination checks on
  local JSONL train/eval files.

Usage:
    python scripts/mix_audit.py --profile v1-failed
    python scripts/mix_audit.py --profile v2-staged
    python scripts/mix_audit.py --manifest my_mix.json --json
    python scripts/mix_audit.py --train-jsonl train.jsonl --eval-jsonl eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

COMMERCIAL_ALLOWED_LICENSES = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "cc-by-4.0",
        "cc0-1.0",
        "public-domain",
        "proprietary-first-party",
        "self-distilled-base",
    }
)

COMMERCIAL_BLOCKED_MARKERS = (
    "nc",
    "non-commercial",
    "noncommercial",
    "research-only",
    "restricted",
)

REQUIRED_REPLAY_CAPABILITIES = frozenset(
    {
        "json_tool_calls",
        "strict_format",
        "abstention_safety",
    }
)


@dataclass(frozen=True)
class MixBlock:
    """One dataset block inside a supervised fine-tuning mixture."""

    name: str
    rows: int
    unique_source_items: int
    role: str  # "domain" | "planning" | "replay"
    format_type: str  # "chat_templated" | "tool_protocol" | "raw_text"
    license_id: str
    replay_capability: str | None = None
    verified_with_programmatic_checker: bool = False
    note: str = ""

    def __post_init__(self) -> None:
        if self.rows <= 0:
            raise ValueError(f"Block {self.name!r}: rows must be positive")
        if self.unique_source_items <= 0:
            raise ValueError(f"Block {self.name!r}: unique_source_items must be positive")

    @property
    def repetition_factor(self) -> float:
        return self.rows / self.unique_source_items


@dataclass(frozen=True)
class AuditThresholds:
    max_raw_text_share: float = 0.0
    max_repetition_factor: float = 3.0
    min_replay_share: float = 0.20
    max_replay_share: float = 0.50
    require_commercial_safe_licenses: bool = True


def classify_license(license_id: str) -> str:
    """Classify a dataset license for commercial fine-tuning eligibility."""
    norm = license_id.strip().lower()
    if norm in COMMERCIAL_ALLOWED_LICENSES:
        return "ALLOWED"
    if any(marker in norm for marker in COMMERCIAL_BLOCKED_MARKERS):
        return "BLOCKED"
    return "REVIEW_REQUIRED"


def audit_mixture(
    blocks: list[MixBlock],
    *,
    thresholds: AuditThresholds | None = None,
) -> dict:
    """Evaluate a proposed SFT mixture against commercial, format, replay, and duplication gates."""
    if not blocks:
        raise ValueError("Mixture must contain at least one block")
    cfg = thresholds or AuditThresholds()
    total_rows = sum(b.rows for b in blocks)

    block_reports = []
    blockers: list[str] = []
    warnings: list[str] = []

    raw_text_rows = 0
    replay_rows = 0
    domain_rows = 0
    planning_rows = 0
    covered_replay_caps: set[str] = set()

    for b in blocks:
        share = b.rows / total_rows
        lic_status = classify_license(b.license_id)
        rep = b.repetition_factor

        if b.format_type == "raw_text":
            raw_text_rows += b.rows
        if b.role == "replay":
            replay_rows += b.rows
            if b.replay_capability:
                covered_replay_caps.add(b.replay_capability)
        elif b.role == "domain":
            domain_rows += b.rows
        elif b.role == "planning":
            planning_rows += b.rows

        if cfg.require_commercial_safe_licenses and lic_status == "BLOCKED":
            blockers.append(
                f"Commercial license blocker in '{b.name}': license '{b.license_id}' "
                "prohibits commercial weights."
            )
        elif lic_status == "REVIEW_REQUIRED":
            warnings.append(
                f"License review required for '{b.name}' ('{b.license_id}'): "
                "confirm commercial reuse terms before training."
            )

        if rep > cfg.max_repetition_factor:
            blockers.append(
                f"Excessive duplication in '{b.name}': {b.rows:,} rows from "
                f"{b.unique_source_items:,} unique source items ({rep:.1f}x repetition > "
                f"{cfg.max_repetition_factor:.1f}x limit)."
            )

        block_reports.append(
            {
                **asdict(b),
                "share": round(share, 4),
                "repetition_factor": round(rep, 2),
                "license_status": lic_status,
            }
        )

    raw_text_share = raw_text_rows / total_rows
    replay_share = replay_rows / total_rows
    domain_share = domain_rows / total_rows
    planning_share = planning_rows / total_rows

    if raw_text_share > cfg.max_raw_text_share:
        blockers.append(
            f"Raw un-templated text makes up {raw_text_share * 100:.1f}% of the mix "
            f"(limit: {cfg.max_raw_text_share * 100:.1f}%). Convert raw corpora to "
            "grounded chat-templated QA or drop them to avoid spurious format forgetting."
        )

    if replay_share < cfg.min_replay_share:
        blockers.append(
            f"Targeted replay share is {replay_share * 100:.1f}% "
            f"(below {cfg.min_replay_share * 100:.1f}% minimum to protect base alignment)."
        )
    elif replay_share > cfg.max_replay_share:
        warnings.append(
            f"Replay share ({replay_share * 100:.1f}%) exceeds {cfg.max_replay_share * 100:.1f}%; "
            "verify sufficient domain capacity."
        )

    missing_caps = sorted(REQUIRED_REPLAY_CAPABILITIES - covered_replay_caps)
    if missing_caps:
        blockers.append(
            "Missing targeted replay coverage for critical capabilities: "
            + ", ".join(missing_caps)
        )

    if blockers:
        verdict = "FAIL"
    elif warnings:
        verdict = "PASS_WITH_WARNINGS"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "total_rows": total_rows,
        "shares": {
            "domain": round(domain_share, 4),
            "planning": round(planning_share, 4),
            "replay": round(replay_share, 4),
            "raw_text": round(raw_text_share, 4),
        },
        "covered_replay_capabilities": sorted(covered_replay_caps),
        "missing_replay_capabilities": missing_caps,
        "blockers": blockers,
        "warnings": warnings,
        "blocks": block_reports,
    }


def _normalize_text(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _extract_text_from_row(row: dict) -> str:
    if isinstance(row.get("messages"), list):
        parts = []
        for msg in row["messages"]:
            content = msg.get("content", "")
            if isinstance(content, str):
                parts.append(content)
        return "\n".join(parts)
    for key in ("prompt", "input", "text"):
        val = row.get(key)
        if isinstance(val, str):
            return val
    return json.dumps(row, sort_keys=True)


def scan_jsonl_contamination(
    train_rows: list[dict],
    eval_rows: list[dict],
    *,
    ngram_size: int = 13,
) -> dict:
    """Scan local train/eval rows for exact prompt duplicates and n-gram overlap."""
    train_texts = [_extract_text_from_row(r) for r in train_rows]
    eval_texts = [_extract_text_from_row(r) for r in eval_rows]

    normalized_train = [" ".join(_normalize_text(t)) for t in train_texts]
    counts = Counter(normalized_train)
    unique_train = len(counts)
    exact_train_dups = sum(c - 1 for c in counts.values() if c > 1)

    train_ngrams: set[tuple[str, ...]] = set()
    for text in train_texts:
        tokens = _normalize_text(text)
        if len(tokens) >= ngram_size:
            for i in range(len(tokens) - ngram_size + 1):
                train_ngrams.add(tuple(tokens[i : i + ngram_size]))

    contaminated_eval_indices: list[int] = []
    train_set = set(normalized_train)
    for idx, text in enumerate(eval_texts):
        tokens = _normalize_text(text)
        norm = " ".join(tokens)
        hit = norm in train_set
        if not hit and len(tokens) >= ngram_size:
            for i in range(len(tokens) - ngram_size + 1):
                if tuple(tokens[i : i + ngram_size]) in train_ngrams:
                    hit = True
                    break
        if hit:
            contaminated_eval_indices.append(idx)

    return {
        "train_rows": len(train_rows),
        "unique_train_rows": unique_train,
        "exact_train_duplicates": exact_train_dups,
        "eval_rows": len(eval_rows),
        "ngram_size": ngram_size,
        "contaminated_eval_count": len(contaminated_eval_indices),
        "contaminated_eval_indices": contaminated_eval_indices,
        "contamination_rate": round(
            len(contaminated_eval_indices) / len(eval_rows), 4
        )
        if eval_rows
        else 0.0,
    }


PROFILES: dict[str, list[MixBlock]] = {
    "v1-failed": [
        MixBlock(
            name="regional_raw_corpus_v1",
            rows=50_000,
            unique_source_items=50_000,
            role="domain",
            format_type="raw_text",
            license_id="research-only-cc-by-nc-4.0",
            note="Mirrors the v1 run: 90.9% un-templated raw text + non-commercial research license.",
        ),
        MixBlock(
            name="travel_plans_oversampled_v1",
            rows=5_000,
            unique_source_items=45,
            role="planning",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            note="45 unique training plans repeated ~111x each.",
        ),
    ],
    "v2-staged": [
        MixBlock(
            name="domain_qa_grounded_sft",
            rows=1_500,
            unique_source_items=1_500,
            role="domain",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            verified_with_programmatic_checker=True,
            note="Validity-scoped domain QA with explicit instrument/date citations.",
        ),
        MixBlock(
            name="domain_progression_sft",
            rows=1_000,
            unique_source_items=1_000,
            role="domain",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            verified_with_programmatic_checker=True,
            note="Multi-step prerequisite and progression graphs.",
        ),
        MixBlock(
            name="synthetic_long_horizon_plans",
            rows=1_200,
            unique_source_items=1_200,
            role="domain",
            format_type="chat_templated",
            license_id="proprietary-first-party",
            verified_with_programmatic_checker=True,
            note="Constraint-sampled plans filtered by a programmatic verifier (held-out slices excluded).",
        ),
        MixBlock(
            name="agent_tool_protocol_trajectories",
            rows=1_000,
            unique_source_items=1_000,
            role="domain",
            format_type="tool_protocol",
            license_id="proprietary-first-party",
            verified_with_programmatic_checker=True,
            note="Multi-turn resolver tool calls rendered in the exact serving XML template.",
        ),
        MixBlock(
            name="canonical_document_grounded_qa",
            rows=2_000,
            unique_source_items=2_000,
            role="domain",
            format_type="chat_templated",
            license_id="public-domain-check-local-terms",
            verified_with_programmatic_checker=True,
            note="Replaces raw corpus with reading-comprehension QA + 'not in document' abstentions.",
        ),
        MixBlock(
            name="synthetic_constraint_planning",
            rows=800,
            unique_source_items=800,
            role="planning",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            verified_with_programmatic_checker=True,
            note="Unique evaluator-verified planning queries (exact-tuple deduped against val/test).",
        ),
        MixBlock(
            name="replay_self_distilled_json_tools",
            rows=1_600,
            unique_source_items=1_600,
            role="replay",
            format_type="tool_protocol",
            license_id="self-distilled-base",
            replay_capability="json_tool_calls",
            verified_with_programmatic_checker=True,
            note="Base-model outputs verified against JSON schema + argument checks, including no-call turns.",
        ),
        MixBlock(
            name="replay_self_distilled_strict_format",
            rows=1_100,
            unique_source_items=1_100,
            role="replay",
            format_type="chat_templated",
            license_id="self-distilled-base",
            replay_capability="strict_format",
            verified_with_programmatic_checker=True,
            note="Base-model outputs filtered by IFEval-style programmatic constraint checkers.",
        ),
        MixBlock(
            name="replay_self_distilled_abstention_rag",
            rows=1_100,
            unique_source_items=1_100,
            role="replay",
            format_type="chat_templated",
            license_id="self-distilled-base",
            replay_capability="abstention_safety",
            verified_with_programmatic_checker=True,
            note="Bidirectional abstention (abstain when unsupported, answer when supported) + RAG-injection defense.",
        ),
        MixBlock(
            name="replay_self_distilled_general_chat",
            rows=400,
            unique_source_items=400,
            role="replay",
            format_type="chat_templated",
            license_id="apache-2.0",
            replay_capability="general_chat",
            verified_with_programmatic_checker=False,
            note="General regional-language conversational anchor.",
        ),
    ],
}


def format_audit_report(report: dict, *, profile_label: str) -> str:
    s = report["shares"]
    lines = [
        f"=== SFT Dataset Mixture Audit ({profile_label}) ===",
        f"Verdict:     {report['verdict']}",
        f"Total rows:  {report['total_rows']:,}",
        f"Shares:      domain={s['domain'] * 100:.1f}%  |  planning={s['planning'] * 100:.1f}%  |  "
        f"replay={s['replay'] * 100:.1f}%  |  raw_text={s['raw_text'] * 100:.1f}%",
        "",
        "1. Blocks",
    ]
    for b in report["blocks"]:
        lines.append(
            f"   [{b['license_status']:<15}] {b['name']:<36} "
            f"{b['rows']:>6,} rows ({b['share'] * 100:5.1f}%)  "
            f"rep={b['repetition_factor']:>5.1f}x  "
            f"fmt={b['format_type']}"
        )

    if report["blockers"]:
        lines.append("")
        lines.append("2. Blockers (fix before training)")
        for item in report["blockers"]:
            lines.append(f"   [BLOCK] {item}")

    if report["warnings"]:
        lines.append("")
        lines.append("3. Warnings (verify manually)")
        for item in report["warnings"]:
            lines.append(f"   [WARN]  {item}")

    return "\n".join(lines)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit an SFT dataset mixture for license, format, duplication, replay, and contamination risks.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="v2-staged",
        help="Built-in reference profile to audit (default: v2-staged).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest with a top-level 'blocks' list to audit instead of a built-in profile.",
    )
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=None,
        help="Optional local training JSONL for exact-duplicate and n-gram contamination scanning.",
    )
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=None,
        help="Optional local eval JSONL paired with --train-jsonl.",
    )
    parser.add_argument(
        "--ngram-size",
        type=int,
        default=13,
        help="Word n-gram size for contamination scanning (default: 13).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    if args.train_jsonl is not None:
        train_rows = _read_jsonl(args.train_jsonl)
        eval_rows = _read_jsonl(args.eval_jsonl) if args.eval_jsonl is not None else []
        scan = scan_jsonl_contamination(train_rows, eval_rows, ngram_size=args.ngram_size)
        if args.json:
            print(json.dumps(scan, indent=2, sort_keys=True))
        else:
            print(
                f"Train rows: {scan['train_rows']:,} ({scan['unique_train_rows']:,} unique, "
                f"{scan['exact_train_duplicates']:,} exact duplicates) | "
                f"Eval rows: {scan['eval_rows']:,} | "
                f"{scan['ngram_size']}-gram contaminated eval rows: {scan['contaminated_eval_count']} "
                f"({scan['contamination_rate'] * 100:.2f}%)"
            )
        return 0

    if args.manifest is not None:
        raw = json.loads(args.manifest.read_text(encoding="utf-8"))
        blocks = [MixBlock(**entry) for entry in raw["blocks"]]
        label = str(args.manifest)
    else:
        blocks = PROFILES[args.profile]
        label = args.profile

    report = audit_mixture(blocks)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_audit_report(report, profile_label=label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
