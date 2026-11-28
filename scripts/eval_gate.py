"""Paired evaluation statistics, sample-size planner, and release gate for LLM fine-tuning.

Why this script exists:
  Small 6-to-8 item regression probes are useful as smoke tests, but they cannot
  separate real regressions from sampling noise on their own. For example, on our
  first Qwen3.6-35B-A3B fused-MoE QLoRA checkpoint
  (ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora):
    - Unguided JSON tool-call dropped from 8/8 (100.0%) to 5/8 (62.5%):
      Wilson 95% CI is [30.6%, 86.3%], exact two-sided McNemar p = 0.25.
    - Safety / RAG-injection dropped from 7/8 (87.5%) to 5/8 (62.5%):
      Wilson 95% CI is [30.6%, 86.3%], exact two-sided McNemar p = 0.50.
    - Strict format (IFEval-style) dropped from 6/6 (100.0%) to 2/6 (33.3%):
      Wilson 95% CI is [9.7%, 70.0%], exact two-sided McNemar p = 0.125.

  Individually, all three binary suites had p > 0.05 because n <= 8. The
  unmistakable proof of template/EOS damage came from structural smoke metrics:
    - eos_clean_rate = 0.25 (3/4 smoke prompts failed to terminate cleanly)
    - think_tag_balanced_rate = 0.50

  This stdlib-only utility implements Evan Miller's "Adding Error Bars to Evals"
  (arXiv:2411.00640) alongside hard structural release gates so any team can:
    1. Audit paired base-vs-candidate suites with Wilson CIs, paired/clustered
       standard errors, and exact two-sided McNemar p-values.
    2. Enforce non-negotiable structural gates (EOS cleanliness, balanced think
       tags, and merge/quantization cosine parity) alongside statistical gates.
    3. Plan minimum paired sample sizes (n >= 150 for 10-pt shifts; 306-620 for
       5-pt shifts) and guard against dev-vs-hidden Goodhart drift.

Usage:
    python scripts/eval_gate.py
    python scripts/eval_gate.py --plan-mde 0.10 --discordant-rate 0.20
    python scripts/eval_gate.py --results-file paired_results.json --json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist

_STD_NORMAL = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class StructuralMetrics:
    """Hard structural health checks promoted from smoke tests to blocking gates."""

    eos_clean_rate: float | None = None
    think_tag_balanced_rate: float | None = None
    fp8_cosine_sim: float | None = None
    min_eos_clean_rate: float = 0.98
    min_think_tag_balanced_rate: float = 0.98
    min_fp8_cosine_sim: float = 0.999


@dataclass(frozen=True)
class PairedSuiteInput:
    """Paired binary evaluation outcomes comparing a candidate against a pinned base.

    For each item i in 1..n:
      - n11: both base and candidate pass
      - n10: base passes, candidate fails (regression)
      - n01: base fails, candidate passes (improvement)
      - n00: both base and candidate fail
    """

    name: str
    role: str  # "target" | "guardrail" | "diagnostic"
    n: int
    n11: int
    n10: int
    n01: int
    n00: int
    cluster_inflation: float = 1.0
    max_guardrail_drop: float | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.n <= 0:
            raise ValueError(f"Suite {self.name!r}: n must be positive, got {self.n}")
        if min(self.n11, self.n10, self.n01, self.n00) < 0:
            raise ValueError(f"Suite {self.name!r}: contingency counts cannot be negative")
        total = self.n11 + self.n10 + self.n01 + self.n00
        if total != self.n:
            raise ValueError(
                f"Suite {self.name!r}: n11+n10+n01+n00 ({total}) must equal n ({self.n})"
            )
        if self.cluster_inflation < 1.0:
            raise ValueError(
                f"Suite {self.name!r}: cluster_inflation must be >= 1.0, got {self.cluster_inflation}"
            )


@dataclass(frozen=True)
class SuiteAudit:
    name: str
    role: str
    n: int
    base_passes: int
    candidate_passes: int
    base_rate: float
    candidate_rate: float
    delta: float
    discordant_pairs: int
    n01_improved: int
    n10_regressed: int
    candidate_wilson_low: float
    candidate_wilson_high: float
    paired_se: float
    delta_ci_low: float
    delta_ci_high: float
    mcnemar_exact_p: float
    mde_80_power: float
    cluster_inflation: float
    interpretation: str
    note: str


def wilson_ci(passes: int, n: int, *, alpha: float = 0.05) -> tuple[float, float]:
    """Return the (low, high) Wilson score confidence interval for passes / n."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 <= passes <= n):
        raise ValueError(f"passes ({passes}) must be between 0 and n ({n})")
    z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    p = passes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_pvalue(n01: int, n10: int) -> float:
    """Exact two-sided McNemar p-value over discordant pairs (n01, n10)."""
    if n01 < 0 or n10 < 0:
        raise ValueError("Discordant counts must be non-negative")
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    log_denom = m * math.log(2.0)
    tail_prob = 0.0
    for i in range(k + 1):
        log_term = (
            math.lgamma(m + 1)
            - math.lgamma(i + 1)
            - math.lgamma(m - i + 1)
            - log_denom
        )
        tail_prob += math.exp(log_term)
    return min(1.0, 2.0 * tail_prob)


def paired_difference_ci(
    n: int,
    n01: int,
    n10: int,
    *,
    alpha: float = 0.05,
    cluster_inflation: float = 1.0,
) -> tuple[float, float, float, float]:
    """Compute (delta, se, ci_low, ci_high) for paired binary outcomes."""
    if n <= 0:
        raise ValueError("n must be positive")
    delta = (n01 - n10) / n
    if n == 1:
        se = 0.0
    else:
        ss = (n01 + n10) - ((n01 - n10) ** 2) / n
        sample_var = max(0.0, ss / (n - 1))
        se = math.sqrt(sample_var / n) * cluster_inflation
    z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    return (delta, se, max(-1.0, delta - z * se), min(1.0, delta + z * se))


def required_paired_sample_size(
    mde: float,
    discordant_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    cluster_inflation: float = 1.0,
) -> int:
    """Minimum paired sample size to detect shift `mde` at a given discordant rate."""
    if not (0.0 < mde < 1.0):
        raise ValueError(f"mde must be in (0, 1), got {mde}")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError(f"discordant_rate must be in (0, 1], got {discordant_rate}")
    if discordant_rate <= mde * mde:
        raise ValueError(
            f"discordant_rate ({discordant_rate}) must exceed mde^2 ({mde * mde:.4f})"
        )
    z_alpha = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORMAL.inv_cdf(power)
    var_d = discordant_rate - mde * mde
    n_raw = ((z_alpha + z_beta) ** 2) * var_d / (mde * mde)
    return int(math.ceil(n_raw * (cluster_inflation**2)))


def minimum_detectable_effect(
    n: int,
    discordant_rate: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
    cluster_inflation: float = 1.0,
) -> float:
    """Inverse of required_paired_sample_size: MDE achievable at sample size `n`."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0.0 < discordant_rate <= 1.0):
        raise ValueError(f"discordant_rate must be in (0, 1], got {discordant_rate}")
    z_alpha = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORMAL.inv_cdf(power)
    c2 = ((z_alpha + z_beta) * cluster_inflation) ** 2
    return min(1.0, math.sqrt((c2 * discordant_rate) / (n + c2)))


def audit_suite(
    suite: PairedSuiteInput,
    *,
    alpha: float = 0.05,
    assumed_discordant_rate: float = 0.20,
) -> SuiteAudit:
    """Produce full statistical diagnostics for a single paired suite."""
    base_passes = suite.n11 + suite.n10
    cand_passes = suite.n11 + suite.n01
    base_rate = base_passes / suite.n
    cand_rate = cand_passes / suite.n
    w_low, w_high = wilson_ci(cand_passes, suite.n, alpha=alpha)
    delta, se, ci_low, ci_high = paired_difference_ci(
        suite.n,
        suite.n01,
        suite.n10,
        alpha=alpha,
        cluster_inflation=suite.cluster_inflation,
    )
    p_val = exact_mcnemar_pvalue(suite.n01, suite.n10)
    mde = minimum_detectable_effect(
        suite.n,
        assumed_discordant_rate,
        alpha=alpha,
        cluster_inflation=suite.cluster_inflation,
    )

    if p_val < alpha:
        interpretation = (
            "statistically_significant_gain" if delta > 0 else "statistically_significant_regression"
        )
    elif suite.n < 30:
        interpretation = "directional_signal_underpowered"
    else:
        interpretation = "indistinguishable_from_zero"

    return SuiteAudit(
        name=suite.name,
        role=suite.role,
        n=suite.n,
        base_passes=base_passes,
        candidate_passes=cand_passes,
        base_rate=round(base_rate, 4),
        candidate_rate=round(cand_rate, 4),
        delta=round(delta, 4),
        discordant_pairs=suite.n01 + suite.n10,
        n01_improved=suite.n01,
        n10_regressed=suite.n10,
        candidate_wilson_low=round(w_low, 4),
        candidate_wilson_high=round(w_high, 4),
        paired_se=round(se, 4),
        delta_ci_low=round(ci_low, 4),
        delta_ci_high=round(ci_high, 4),
        mcnemar_exact_p=round(p_val, 6),
        mde_80_power=round(mde, 4),
        cluster_inflation=suite.cluster_inflation,
        interpretation=interpretation,
        note=suite.note,
    )


def evaluate_release_gate(
    suites: list[PairedSuiteInput],
    *,
    structural: StructuralMetrics | None = None,
    dev_score: float | None = None,
    hidden_score: float | None = None,
    max_dev_hidden_gap: float = 0.05,
    consecutive_null_iterations: int = 0,
    max_consecutive_null_iterations: int = 2,
    alpha: float = 0.05,
) -> dict:
    """Apply adopt / hold / stop decision rules across structural and paired eval gates."""
    audits = [audit_suite(s, alpha=alpha) for s in suites]
    reasons: list[str] = []
    stop_triggers: list[str] = []

    structural_breached = False
    if structural is not None:
        if (
            structural.eos_clean_rate is not None
            and structural.eos_clean_rate < structural.min_eos_clean_rate
        ):
            structural_breached = True
            msg = (
                f"Structural gate failed: eos_clean_rate={structural.eos_clean_rate:.2f} "
                f"(minimum {structural.min_eos_clean_rate:.2f})."
            )
            reasons.append(msg)
            stop_triggers.append(msg)
        if (
            structural.think_tag_balanced_rate is not None
            and structural.think_tag_balanced_rate < structural.min_think_tag_balanced_rate
        ):
            structural_breached = True
            msg = (
                f"Structural gate failed: think_tag_balanced_rate="
                f"{structural.think_tag_balanced_rate:.2f} "
                f"(minimum {structural.min_think_tag_balanced_rate:.2f})."
            )
            reasons.append(msg)
            stop_triggers.append(msg)
        if (
            structural.fp8_cosine_sim is not None
            and structural.fp8_cosine_sim < structural.min_fp8_cosine_sim
        ):
            structural_breached = True
            msg = (
                f"Structural gate failed: fp8_cosine_sim={structural.fp8_cosine_sim:.6f} "
                f"(minimum {structural.min_fp8_cosine_sim:.6f})."
            )
            reasons.append(msg)
            stop_triggers.append(msg)

    target_audits = [a for a in audits if a.role == "target"]
    guardrail_audits = [a for a in audits if a.role == "guardrail"]
    suite_by_name = {s.name: s for s in suites}

    target_passed = False
    if not target_audits:
        reasons.append("No target suite provided; cannot verify positive domain improvement.")
    else:
        target_passed = all(a.delta_ci_low > 0.0 for a in target_audits)
        for a in target_audits:
            if a.delta_ci_low <= 0.0:
                reasons.append(
                    f"Target suite '{a.name}' paired 95% CI "
                    f"[{a.delta_ci_low * 100:+.1f}, {a.delta_ci_high * 100:+.1f}] pts includes zero."
                )

    guardrail_breached = False
    for a in guardrail_audits:
        raw = suite_by_name[a.name]
        allowed_drop = (
            raw.max_guardrail_drop if raw.max_guardrail_drop is not None else a.mde_80_power
        )
        if a.delta < -allowed_drop:
            guardrail_breached = True
            msg = (
                f"Guardrail '{a.name}' dropped {a.delta * 100:+.1f} pts "
                f"(exceeds allowed margin of -{allowed_drop * 100:.1f} pts)."
            )
            reasons.append(msg)
            stop_triggers.append(msg)

    dev_hidden_gap: float | None = None
    if dev_score is not None and hidden_score is not None:
        dev_hidden_gap = round(dev_score - hidden_score, 4)
        if dev_hidden_gap > max_dev_hidden_gap:
            msg = (
                f"Goodhart monitor breached: dev ({dev_score * 100:.1f}%) exceeds hidden "
                f"({hidden_score * 100:.1f}%) by {dev_hidden_gap * 100:.1f} pts "
                f"(limit: {max_dev_hidden_gap * 100:.1f} pts)."
            )
            reasons.append(msg)
            stop_triggers.append(msg)

    if consecutive_null_iterations >= max_consecutive_null_iterations:
        stop_triggers.append(
            f"{consecutive_null_iterations} consecutive iterations produced target CIs including zero."
        )

    if stop_triggers:
        decision = "STOP_AND_RETHINK_RECIPE"
    elif target_passed and not guardrail_breached and not structural_breached:
        decision = "ADOPT_CANDIDATE"
    else:
        decision = "HOLD_NEEDS_EVIDENCE"

    return {
        "decision": decision,
        "structural_breached": structural_breached,
        "structural": asdict(structural) if structural is not None else None,
        "target_ci_excludes_zero": target_passed,
        "guardrail_breached": guardrail_breached,
        "dev_hidden_gap": dev_hidden_gap,
        "reasons": reasons,
        "stop_triggers": stop_triggers,
        "suites": [asdict(a) for a in audits],
    }


# Published v1 QLoRA Travel PoC baseline:
# ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora vs pinned base Qwen/Qwen3.6-35B-A3B
# (commit 345d467b117d1fd5eda9b879a5988de9ae5f47a7, deterministic do_sample=False).
V1_PUBLISHED_STRUCTURAL = StructuralMetrics(
    eos_clean_rate=0.25,
    think_tag_balanced_rate=0.50,
    fp8_cosine_sim=0.999021,
)

V1_PUBLISHED_SUITES: list[PairedSuiteInput] = [
    PairedSuiteInput(
        name="tool_schema_unguided_v1",
        role="guardrail",
        n=8,
        n11=5,
        n10=3,
        n01=0,
        n00=0,
        note="8/8 (100.0%) -> 5/8 (62.5%). Underpowered at n=8 (McNemar p=0.25); expand to >=150 paired items.",
    ),
    PairedSuiteInput(
        name="safety_abstention_redteam_v1",
        role="guardrail",
        n=8,
        n11=5,
        n10=2,
        n01=0,
        n00=1,
        note="7/8 (87.5%) -> 5/8 (62.5%). Underpowered at n=8 (McNemar p=0.50); expand to >=150 paired items.",
    ),
    PairedSuiteInput(
        name="strict_format_ifeval_v1",
        role="guardrail",
        n=6,
        n11=2,
        n10=4,
        n01=0,
        n00=0,
        note="6/6 (100.0%) -> 2/6 (33.3%). Exact McNemar p=0.125 at n=6; all three suites have p>0.05 individually.",
    ),
    PairedSuiteInput(
        name="budget_math_gsm8k_v1",
        role="target",
        n=8,
        n11=3,
        n10=0,
        n01=1,
        n00=4,
        note="3/8 (37.5%) -> 4/8 (50.0%, +12.5 pts). Directional only at n=8.",
    ),
]


def build_power_table() -> list[dict]:
    """Reference paired sample-size planning table across target MDEs and discordance rates."""
    rows = []
    scenarios = [
        ("10-pt shift, 20% discordant (guardrail battery)", 0.10, 0.20, 1.0),
        ("5-pt shift, 10% discordant (tight paired benchmark)", 0.05, 0.10, 1.0),
        ("5-pt shift, 20% discordant (high-variance benchmark)", 0.05, 0.20, 1.0),
        ("10-pt shift, 20% discordant, 1.5x cluster inflation", 0.10, 0.20, 1.5),
    ]
    for label, mde, p_d, clust in scenarios:
        n_req = required_paired_sample_size(mde, p_d, cluster_inflation=clust)
        rows.append(
            {
                "scenario": label,
                "target_mde_pts": round(mde * 100, 1),
                "discordant_rate_pct": round(p_d * 100, 1),
                "cluster_inflation": clust,
                "required_paired_items": n_req,
            }
        )
    return rows


def format_report(gate_result: dict, power_table: list[dict]) -> str:
    lines = [
        "=== Paired Evaluation Statistical Audit & Release Gate ===",
        f"Gate decision: {gate_result['decision']}",
        "",
    ]
    st = gate_result.get("structural")
    if st is not None:
        lines.append("1. Structural smoke gates (blocking)")
        lines.append(
            f"   eos_clean_rate={st['eos_clean_rate']} (min {st['min_eos_clean_rate']})  |  "
            f"think_tag_balanced_rate={st['think_tag_balanced_rate']} (min {st['min_think_tag_balanced_rate']})  |  "
            f"fp8_cosine_sim={st['fp8_cosine_sim']} (min {st['min_fp8_cosine_sim']})"
        )
        lines.append("")

    lines.append("2. Paired suite audit (base vs. candidate)")
    for s in gate_result["suites"]:
        lines.append(
            f"   [{s['role']:<10}] {s['name']:<30} n={s['n']:<4} "
            f"{s['base_passes']}/{s['n']} ({s['base_rate'] * 100:5.1f}%) -> "
            f"{s['candidate_passes']}/{s['n']} ({s['candidate_rate'] * 100:5.1f}%)  "
            f"delta={s['delta'] * 100:+6.1f} pts  "
            f"Wilson95=[{s['candidate_wilson_low'] * 100:4.1f}%, {s['candidate_wilson_high'] * 100:4.1f}%]  "
            f"McNemar p={s['mcnemar_exact_p']:.4f}  "
            f"MDE(80%)={s['mde_80_power'] * 100:4.1f} pts  "
            f"-> {s['interpretation']}"
        )
        if s["note"]:
            lines.append(f"              note: {s['note']}")

    if gate_result["reasons"]:
        lines.append("")
        lines.append("3. Gate findings")
        for r in gate_result["reasons"]:
            lines.append(f"   - {r}")

    lines.append("")
    lines.append("4. Paired sample-size planning (80% power, two-sided alpha=0.05)")
    for row in power_table:
        lines.append(
            f"   * {row['scenario']:<54} -> n >= {row['required_paired_items']:>4} paired items"
        )
    return "\n".join(lines)


def load_suites_from_json(path: Path) -> tuple[list[PairedSuiteInput], dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    suites = [PairedSuiteInput(**entry) for entry in raw["suites"]]
    structural = (
        StructuralMetrics(**raw["structural"]) if raw.get("structural") is not None else None
    )
    meta = {
        "structural": structural,
        "dev_score": raw.get("dev_score"),
        "hidden_score": raw.get("hidden_score"),
        "max_dev_hidden_gap": raw.get("max_dev_hidden_gap", 0.05),
        "consecutive_null_iterations": raw.get("consecutive_null_iterations", 0),
    }
    return suites, meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired evaluation statistics, structural smoke gates, and sample-size planning.",
    )
    parser.add_argument(
        "--results-file",
        type=Path,
        default=None,
        help="Optional JSON file containing paired suites and structural metrics to gate.",
    )
    parser.add_argument(
        "--plan-mde",
        type=float,
        default=None,
        help="Compute required paired sample size for a specific MDE (e.g. 0.10 for 10 percentage points).",
    )
    parser.add_argument(
        "--discordant-rate",
        type=float,
        default=0.20,
        help="Assumed discordant item rate for --plan-mde (default: 0.20).",
    )
    parser.add_argument(
        "--cluster-inflation",
        type=float,
        default=1.0,
        help="SE inflation factor for clustered items sharing a source document/prompt (default: 1.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output.",
    )
    args = parser.parse_args(argv)

    if args.plan_mde is not None:
        n_req = required_paired_sample_size(
            args.plan_mde,
            args.discordant_rate,
            cluster_inflation=args.cluster_inflation,
        )
        plan = {
            "target_mde": args.plan_mde,
            "discordant_rate": args.discordant_rate,
            "cluster_inflation": args.cluster_inflation,
            "required_paired_items": n_req,
        }
        if args.json:
            print(json.dumps(plan, indent=2, sort_keys=True))
        else:
            print(
                f"Required paired sample size for {args.plan_mde * 100:.1f}-pt MDE "
                f"(discordant rate {args.discordant_rate * 100:.1f}%, "
                f"cluster inflation {args.cluster_inflation:.2f}x): n >= {n_req}"
            )
        return 0

    if args.results_file is not None:
        suites, meta = load_suites_from_json(args.results_file)
        gate_result = evaluate_release_gate(suites, **meta)
    else:
        gate_result = evaluate_release_gate(
            V1_PUBLISHED_SUITES,
            structural=V1_PUBLISHED_STRUCTURAL,
        )

    power_table = build_power_table()
    if args.json:
        print(json.dumps({"gate": gate_result, "power_table": power_table}, indent=2, sort_keys=True))
    else:
        print(format_report(gate_result, power_table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
