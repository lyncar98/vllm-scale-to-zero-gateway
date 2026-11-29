"""Pre-training SFT mixture, DPO pair quality, stratum coverage, and contamination auditor.

Why this script exists:
  Two rounds of post-mortem analysis revealed five distinct data-pipeline traps
  that are cheap to catch BEFORE spending GPU hours:
    1. Off-format training rows: In our Travel PoC checkpoint
       (ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora), 100% of all 55,000
       rows bypassed the model's official chat template (50,000 plain-text
       regional documents + 5,000 plain-markdown planning rows), driving
       eos_clean_rate down to 0.25 and think_tag_balanced_rate down to 0.50.
    2. Extreme oversampling: 5,000 rows from 45 unique plans (~111x repetition).
    3. License & redistribution hygiene: even open-access mixed-license corpora
       (Apache-2.0 + CC0 + ODC-By + CC-BY + entity-size clauses) should be
       flagged explicitly before republishing weights under a single license.
    4. Silent SQL/export truncation: `ORDER BY subject LIMIT 1000` can cut off
       alphabetically halfway through the catalog, leaving core subjects or
       grade levels at 0% coverage while total row count looks healthy.
    5. Cartoon DPO negatives & length-hacking: DPO pairs where `chosen` is 3x
       longer than `rejected` and `rejected` collapses to a few dozen repeated
       boilerplate stubs teach length bias rather than domain grounding.

  This stdlib-only utility audits SFT mixtures, DPO preference JSONLs, and
  train/eval n-gram contamination locally with no GPU required.

Usage:
    python scripts/mix_audit.py --profile v1-poc
    python scripts/mix_audit.py --profile v2-domain
    python scripts/mix_audit.py --manifest my_mix.json --json
    python scripts/mix_audit.py --dpo-jsonl dpo_pairs.jsonl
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
from statistics import median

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

OFF_TEMPLATE_FORMATS = frozenset(
    {
        "raw_text",
        "raw_markdown_no_chat_template",
    }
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
    format_type: str  # "chat_templated" | "tool_protocol" | "raw_text" | "raw_markdown_no_chat_template"
    license_id: str
    replay_capability: str | None = None
    verified_with_programmatic_checker: bool = False
    covered_strata: int | None = None
    total_expected_strata: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.rows <= 0:
            raise ValueError(f"Block {self.name!r}: rows must be positive")
        if self.unique_source_items <= 0:
            raise ValueError(f"Block {self.name!r}: unique_source_items must be positive")
        if self.covered_strata is not None and self.total_expected_strata is not None:
            if self.total_expected_strata <= 0:
                raise ValueError(f"Block {self.name!r}: total_expected_strata must be positive")

    @property
    def repetition_factor(self) -> float:
        return self.rows / self.unique_source_items

    @property
    def stratum_coverage_ratio(self) -> float | None:
        if self.covered_strata is None or self.total_expected_strata is None:
            return None
        return self.covered_strata / self.total_expected_strata


@dataclass(frozen=True)
class AuditThresholds:
    max_off_template_share: float = 0.0
    max_repetition_factor: float = 3.0
    min_replay_share: float = 0.20
    max_replay_share: float = 0.50
    min_stratum_coverage: float = 0.85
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
    """Evaluate a proposed SFT mixture against format, coverage, duplication, license, and replay gates."""
    if not blocks:
        raise ValueError("Mixture must contain at least one block")
    cfg = thresholds or AuditThresholds()
    total_rows = sum(b.rows for b in blocks)

    block_reports = []
    blockers: list[str] = []
    warnings: list[str] = []

    off_template_rows = 0
    replay_rows = 0
    domain_rows = 0
    planning_rows = 0
    covered_replay_caps: set[str] = set()

    for b in blocks:
        share = b.rows / total_rows
        lic_status = classify_license(b.license_id)
        rep = b.repetition_factor
        cov = b.stratum_coverage_ratio

        if b.format_type in OFF_TEMPLATE_FORMATS:
            off_template_rows += b.rows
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
                f"License / redistribution review required for '{b.name}' ('{b.license_id}'): "
                "verify attribution, entity-size thresholds, and weight-republishing terms."
            )

        if rep > cfg.max_repetition_factor:
            blockers.append(
                f"Excessive duplication in '{b.name}': {b.rows:,} rows from "
                f"{b.unique_source_items:,} unique source items ({rep:.1f}x repetition > "
                f"{cfg.max_repetition_factor:.1f}x limit)."
            )

        if cov is not None and cov < cfg.min_stratum_coverage:
            blockers.append(
                f"Truncated stratum coverage in '{b.name}': only {b.covered_strata}/"
                f"{b.total_expected_strata} strata ({cov * 100:.1f}% < "
                f"{cfg.min_stratum_coverage * 100:.1f}% minimum). Check for SQL LIMIT or "
                "alphabetical ordering truncation."
            )

        block_reports.append(
            {
                **asdict(b),
                "share": round(share, 4),
                "repetition_factor": round(rep, 2),
                "stratum_coverage_ratio": round(cov, 4) if cov is not None else None,
                "license_status": lic_status,
            }
        )

    off_template_share = off_template_rows / total_rows
    replay_share = replay_rows / total_rows
    domain_share = domain_rows / total_rows
    planning_share = planning_rows / total_rows

    if off_template_share > cfg.max_off_template_share:
        blockers.append(
            f"Off-template rows make up {off_template_share * 100:.1f}% of the mix "
            f"(limit: {cfg.max_off_template_share * 100:.1f}%). Render all SFT examples "
            "through the official chat template with assistant-only loss masking."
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
            "off_template": round(off_template_share, 4),
        },
        "covered_replay_capabilities": sorted(covered_replay_caps),
        "missing_replay_capabilities": missing_caps,
        "blockers": blockers,
        "warnings": warnings,
        "blocks": block_reports,
    }


def _response_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("content"), str):
                parts.append(item["content"])
        return "\n".join(parts)
    return str(value or "")


def audit_dpo_pairs(
    pairs: list[dict],
    *,
    min_length_ratio: float = 0.80,
    max_length_ratio: float = 1.25,
    min_unique_rejected_ratio: float = 0.50,
) -> dict:
    """Audit DPO preference pairs for length-hacking bias and repeated stub negatives.

    Catches failure modes like `chosen` averaging 1,278 chars vs `rejected`
    averaging 373 chars (0.29x ratio) or 500 pairs sharing only 34 unique
    boilerplate rejected strings (6.8% uniqueness).
    """
    if not pairs:
        raise ValueError("DPO pair list cannot be empty")

    chosen_lens: list[int] = []
    rejected_lens: list[int] = []
    ratios: list[float] = []
    rejected_texts: list[str] = []

    for row in pairs:
        c_text = _response_text(row.get("chosen"))
        r_text = _response_text(row.get("rejected"))
        c_len = max(1, len(c_text))
        r_len = len(r_text)
        chosen_lens.append(c_len)
        rejected_lens.append(r_len)
        ratios.append(r_len / c_len)
        rejected_texts.append(r_text.strip())

    unique_rejected = len(set(rejected_texts))
    unique_ratio = unique_rejected / len(pairs)
    med_ratio = float(median(ratios))
    mean_chosen = sum(chosen_lens) / len(chosen_lens)
    mean_rejected = sum(rejected_lens) / len(rejected_lens)

    blockers: list[str] = []
    if not (min_length_ratio <= med_ratio <= max_length_ratio):
        blockers.append(
            f"Length-hacking risk: median len(rejected)/len(chosen) is {med_ratio:.2f} "
            f"(outside [{min_length_ratio:.2f}, {max_length_ratio:.2f}]). "
            "Build length-matched hard negatives and enable length normalization."
        )
    if unique_ratio < min_unique_rejected_ratio:
        blockers.append(
            f"Low rejected diversity: only {unique_rejected}/{len(pairs)} unique rejected "
            f"responses ({unique_ratio * 100:.1f}% < {min_unique_rejected_ratio * 100:.1f}%). "
            "Replace boilerplate stubs with domain-specific hard negatives."
        )

    return {
        "verdict": "FAIL" if blockers else "PASS",
        "total_pairs": len(pairs),
        "mean_chosen_chars": round(mean_chosen, 1),
        "mean_rejected_chars": round(mean_rejected, 1),
        "median_rejected_to_chosen_ratio": round(med_ratio, 3),
        "unique_rejected_count": unique_rejected,
        "unique_rejected_ratio": round(unique_ratio, 4),
        "blockers": blockers,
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
    "v1-poc": [
        MixBlock(
            name="latam_open_corpus_v1",
            rows=50_000,
            unique_source_items=50_000,
            role="domain",
            format_type="raw_text",
            license_id="mixed-open-apache-cc0-odc-by-cenia-1b",
            note=(
                "Open-access multi-license corpus (0% CC-BY-NC; >$1B entity clause). "
                "Dropped from SFT for alignment & license hygiene: un-templated raw text eroded EOS/format."
            ),
        ),
        MixBlock(
            name="travel_plans_oversampled_v1",
            rows=5_000,
            unique_source_items=45,
            role="planning",
            format_type="raw_markdown_no_chat_template",
            license_id="cc-by-4.0",
            note="45 unique training plans repeated ~111x and rendered as plain markdown (no ChatML template).",
        ),
    ],
    "v2-domain": [
        MixBlock(
            name="domain_objectives_stratified_sft",
            rows=2_500,
            unique_source_items=2_500,
            role="domain",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            verified_with_programmatic_checker=True,
            covered_strata=100,
            total_expected_strata=110,
            note="Stratified across all subject families & grade levels (held-out slices reserved for eval).",
        ),
        MixBlock(
            name="domain_progression_stratified_sft",
            rows=1_500,
            unique_source_items=1_500,
            role="domain",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            verified_with_programmatic_checker=True,
            covered_strata=100,
            total_expected_strata=109,
            note="Stratified A-Z across all 109 multi-grade progression families (1 of 110 total subject families is single-grade; fixes alphabetical SQL LIMIT truncation).",
        ),
        MixBlock(
            name="verifier_passed_unit_year_plans",
            rows=1_500,
            unique_source_items=1_500,
            role="domain",
            format_type="chat_templated",
            license_id="proprietary-first-party",
            verified_with_programmatic_checker=True,
            note="Synthetic constraint tuples verified against the local canonical domain index.",
        ),
        MixBlock(
            name="live_tool_protocol_trajectories",
            rows=1_500,
            unique_source_items=1_500,
            role="domain",
            format_type="tool_protocol",
            license_id="proprietary-first-party",
            verified_with_programmatic_checker=True,
            note="Multi-turn trajectories locked to the exact production tool wire schema.",
        ),
        MixBlock(
            name="canonical_decree_grounded_qa",
            rows=1_200,
            unique_source_items=1_200,
            role="domain",
            format_type="chat_templated",
            license_id="cc-by-4.0",
            verified_with_programmatic_checker=True,
            note="Grounded QA + explicit 'not in decree' abstentions generated from indexed canonical chunks.",
        ),
        MixBlock(
            name="replay_self_distilled_json_tools",
            rows=1_500,
            unique_source_items=1_500,
            role="replay",
            format_type="tool_protocol",
            license_id="self-distilled-base",
            replay_capability="json_tool_calls",
            verified_with_programmatic_checker=True,
            note="Base-model outputs verified against strict JSON schema + no-call turns (When2Call style).",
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
            note="Base-model outputs filtered by programmatic IFEval-style format checkers (>=50% target language).",
        ),
        MixBlock(
            name="replay_self_distilled_abstention_rag",
            rows=900,
            unique_source_items=900,
            role="replay",
            format_type="chat_templated",
            license_id="self-distilled-base",
            replay_capability="abstention_safety",
            verified_with_programmatic_checker=True,
            note="Bidirectional abstention (refuse unsupported, answer supported) + RAG-injection defense.",
        ),
        MixBlock(
            name="replay_self_distilled_general_chat",
            rows=300,
            unique_source_items=300,
            role="replay",
            format_type="chat_templated",
            license_id="apache-2.0",
            replay_capability="general_chat",
            verified_with_programmatic_checker=False,
            note="General regional conversational anchor.",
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
        f"replay={s['replay'] * 100:.1f}%  |  off_template={s['off_template'] * 100:.1f}%",
        "",
        "1. Blocks",
    ]
    for b in report["blocks"]:
        cov_str = ""
        if b["stratum_coverage_ratio"] is not None:
            cov_str = f"  strata={b['covered_strata']}/{b['total_expected_strata']}"
        lines.append(
            f"   [{b['license_status']:<15}] {b['name']:<36} "
            f"{b['rows']:>6,} rows ({b['share'] * 100:5.1f}%)  "
            f"rep={b['repetition_factor']:>5.1f}x  "
            f"fmt={b['format_type']}{cov_str}"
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
        description="Audit SFT mixtures, DPO preference pairs, stratum coverage, and train/eval contamination.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="v2-domain",
        help="Built-in reference profile to audit (default: v2-domain).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest with a top-level 'blocks' list to audit instead of a built-in profile.",
    )
    parser.add_argument(
        "--dpo-jsonl",
        type=Path,
        default=None,
        help="Optional DPO preference JSONL (chosen/rejected) to audit for length bias and stub negatives.",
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

    if args.dpo_jsonl is not None:
        pairs = _read_jsonl(args.dpo_jsonl)
        dpo_report = audit_dpo_pairs(pairs)
        if args.json:
            print(json.dumps(dpo_report, indent=2, sort_keys=True))
        else:
            print(
                f"DPO Audit: {dpo_report['verdict']} | pairs={dpo_report['total_pairs']:,} | "
                f"mean chars chosen={dpo_report['mean_chosen_chars']} vs rejected={dpo_report['mean_rejected_chars']} | "
                f"median ratio={dpo_report['median_rejected_to_chosen_ratio']} | "
                f"unique rejected={dpo_report['unique_rejected_count']}/{dpo_report['total_pairs']} "
                f"({dpo_report['unique_rejected_ratio'] * 100:.1f}%)"
            )
            for b in dpo_report["blockers"]:
                print(f"   [BLOCK] {b}")
        return 0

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
