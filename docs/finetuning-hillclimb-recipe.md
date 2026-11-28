# Fine-Tuning and Hillclimbing a Hybrid MoE (`Qwen3.6-35B-A3B`): Ground-Truth Post-Mortem & Staged Recipe

This document records the post-mortem of our first domain fine-tune of
`Qwen/Qwen3.6-35B-A3B`
([`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`](https://huggingface.co/ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora)),
the real data-pipeline and serving bugs uncovered when auditing our own stack,
and the staged, verifier-driven hillclimb recipe we built from those findings.

**Epistemic note:** Published findings cited below frequently come from adjacent
models (`Qwen3.5-35B-A3B` shares the same hybrid DeltaNet+GQA MoE family; several
forgetting, replay, and DPO studies evaluate 7–8B dense models). Numbers from our
own checkpoints, merge parity reports, and dataset audits are labeled as observed
ground truth; recipe shares and target hyperparameters are labeled as our
engineering extrapolations.

---

## 1. What actually happened in Run 1 (Travel PoC)

Run 1 was an end-to-end proof of concept validating 4-bit NF4 fused-MoE QLoRA
(`experts4bit-qlora >= 0.58`, `grouped_nf4`, `r=16`, `alpha=32`, `lr=2e-4`,
`max_seq_length=2048`, 1 epoch / 6,875 steps, ~48.3 wall-clock GPU hours on
NVIDIA RTX PRO 4500 Blackwell) and offline BF16/FP8 merge parity on a 55,000-row
mixture:

- `50,000` rows (`90.9%`) from `latam-gpt/LatamGPT-Corpus-1.0` (Open Access /
  Orange release, rev `f29566d1...` — **0% CC-BY-NC**: 52.02% Apache-2.0, 37.82%
  CC0-1.0, 8.20% ODC-By v1.0, 1.68% CC-BY-4.0, with CENIA's commercial threshold
  applying only to entities above $1B USD revenue/capital)
- `5,000` rows (`9.1%`) from `osunlp/TravelPlanner` (45 unique training plans
  repeated ~111× each)

### What worked (already verified)
The fused-MoE quantization and merge pipeline worked cleanly: all `240` adapter
tensors (`926,187,520` trainable parameters across `40` GQA projections and `80`
fused routed expert stacks) merged into pinned BF16 weights with **`0.0` max
BF16 merge rounding error**, BF16 SwiGLU cosine similarity **`0.999996`**, and
dynamic `[128, 128]` FP8 cosine similarity **`0.999021`** (`KL = 4e-6`).

### What broke — and the real smoking gun
Evaluated deterministically (`do_sample=False`, `enable_thinking=False`) against
the exact pinned base commit (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`):

| Metric / Suite | Base | Fine-tuned (v1) | Delta | Ground-truth audit (`scripts/eval_gate.py`) |
|---|---:|---:|---:|---|
| **Structural: `eos_clean_rate`** | — | **`0.25`** | — | **Smoking gun:** 3/4 smoke prompts failed to terminate cleanly |
| **Structural: `think_tag_balanced_rate`** | — | **`0.50`** | — | **Smoking gun:** unbalanced `<think>` tags on half of smoke prompts |
| LATAM travel constraints (`n=12` scenarios) | `63.19%` | **`76.39%`** | **`+13.20`** | In-domain gain (partly reflects 111× plan repetition) |
| Multi-step travel budget arithmetic (`n=8`) | `37.50%` (3/8) | **`50.00%`** (4/8) | **`+12.50`** | Directional only (`n=8`, McNemar `p = 1.00`) |
| Unguided JSON tool-call schema (`n=8`) | `100.00%` (8/8) | `62.50%` (5/8) | `-37.50` | Wilson 95% CI `[30.6%, 86.3%]`; exact McNemar `p = 0.25` (underpowered) |
| Zero-shot abstention & RAG-injection (`n=8`) | `87.50%` (7/8) | `62.50%` (5/8) | `-25.00` | Wilson 95% CI `[30.6%, 86.3%]`; exact McNemar `p = 0.50` (underpowered) |
| Unguided strict format (`n=6`) | `100.00%` (6/6) | `33.33%` (2/6) | `-66.67` | Wilson 95% CI `[9.7%, 70.0%]`; exact McNemar `p = 0.125` (underpowered) |

Two critical insights came straight out of auditing the artifacts:

1. **100% of all 55,000 training rows bypassed Qwen3.6's chat template.** Not
   just the 50,000 raw regional documents — even the 5,000 TravelPlanner rows
   were rendered as plain markdown (`### Query: ... ### Reference: ... ### Plan: ...`)
   without ChatML turn markers or `assistant_only_loss`. The model optimized
   "continue markdown/prose" instead of "emit a clean assistant turn and stop at
   EOS."
2. **All three binary regression suites (`n=8`, `n=8`, `n=6`) had `p > 0.05`
   individually.** At `n <= 8`, small suites cannot prove regressions or fixes on
   their own ([Miller, arXiv:2411.00640](https://arxiv.org/abs/2411.00640)).
   The unmistakable proof of alignment damage was `eos_clean_rate = 0.25` +
   `think_tag_balanced_rate = 0.50` — which must be promoted from informal smoke
   checks into **hard blocking release gates (`>= 0.98`)**.
3. **Training loss (`2.3777 -> 1.4426 -> 1.6532`) was single-step batch-8
   training loss, not `eval_loss`** — because no held-out `eval_dataset` was
   wired into SFT.

Run [`scripts/eval_gate.py`](../scripts/eval_gate.py) and
[`scripts/mix_audit.py --profile v1-poc`](../scripts/mix_audit.py) to reproduce
both audits locally without a GPU.

---

## 2. Five data-pipeline & infrastructure traps to fix *before* retraining

Auditing our own domain dataset exports, trainer, and serving manifests exposed
five concrete bugs that are common across real-world fine-tuning stacks:

1. **Silent SQL `LIMIT` truncation in dataset exporters:** Exporting domain
   records with `ORDER BY subject_family LIMIT 1000` silently cut off
   alphabetically partway through the catalog, leaving core subjects (Math,
   Language, History, English, Sciences) or specific grade levels at **0%
   coverage** while total row counts looked healthy. Always stratify across
   every subject and level, hold out whole strata for eval *before* export, and
   audit stratum coverage with `scripts/mix_audit.py`.
2. **Single-template rigidity:** Formatting every domain example with one
   identical markdown layout teaches brittle template memorization instead of
   conversational grounding. Diversify user phrasing and assistant styles while
   programmatically verifying verbatim citations and codes.
3. **Cartoon DPO negatives with a 3.4× length gap:** Inspecting our initial 500
   DPO pairs revealed that `chosen` averaged ~1,278 characters while `rejected`
   averaged ~373 characters across only 34 unique boilerplate stub strings.
   Training DPO on stub negatives teaches length-hacking rather than domain
   grounding. Replace them with **length-matched (`0.85×–1.15×`), plausible hard
   negatives** (cross-regime authority leaks, adjacent-level swaps, mismatched
   citations, plausible prose missing required indicators) and audit pairs via
   `scripts/mix_audit.py --dpo-jsonl ...`.
4. **DPO `deepcopy(model)` OOM on 35B models:** When no fresh PEFT `lora_config`
   is passed to `DPOTrainer`, standard trainers `deepcopy(model)` for
   `ref_model`, immediately OOMing on a 35B checkpoint. Merge the SFT adapter
   into BF16, pass it as base/ref, and enable `precompute_ref_log_probs=True`
   with `max_length=4096` and NLL-anchored loss (`loss_type=["sigmoid", "sft"]`
   / `rpo_alpha=1.0`, [Iterative RPO, arXiv:2404.19733](https://arxiv.org/abs/2404.19733)).
5. **Serving parser & throughput alignment:** Because our serving architecture
   already mandates **immutable merged FP8 checkpoints baked into container
   images** (no live vLLM LoRA), live MoE/DeltaNet LoRA bugs are moot. The
   actual serving fixes are: (a) aligning thinking vs. non-thinking flags with
   training mode (`enable_thinking=False` for fast tool-calling utility routes),
   (b) passing `--enable-auto-tool-choice --tool-call-parser qwen3_coder` and
   locking a single production tool wire schema before generating synthetic tool
   trajectories, and (c) benchmarking removing `--enforce-eager` on L40S to
   enable CUDA graphs for decode throughput.

---

## 3. The grounded, staged hillclimb recipe

The same four deterministic verifiers (citation/authority validity, strict tool
call schema, unit/year plan constraints, and format/EOS cleanliness) do **four
jobs**: filter synthetic SFT rows, rank on-policy DPO pairs, supply optional
GRPO rewards, and gate releases.

### Stage 0 — Triage & measurement foundation
- Run a cheap **merge-time `λ`-sweep** (`λ in {1.0, 0.7, 0.5, 0.3}`, scaling
  `scaling = (alpha / r) * λ` inside the offline BF16/FP8 merger) on the v1
  adapter to separate step-size overshoot from off-format data damage
  ([arXiv:2412.19512](https://arxiv.org/abs/2412.19512)).
- Expand paired regression guardrails to **`n >= 150` paired items** each
  (`scripts/eval_gate.py --plan-mde 0.10 --discordant-rate 0.20` &rarr;
  `n >= 150`; 5-pt shifts require `306–620`), promote `eos_clean_rate >= 0.98`
  and `think_tag_balanced_rate >= 0.98` to hard blockers, and calibrate any LLM
  rubric judge with **Cohen's κ (`>= 0.6`)** rather than raw agreement.

### Stage 1 — Rebuilt SFT mixture (`~12,000` rows, 100% official chat template)
Drop both raw `LatamGPT-Corpus-1.0` (for alignment & license-hygiene reasons)
and `TravelPlanner` (PoC-only; zero value for domain education tasks):

- **~68.3% stratified domain data (~8,200 rows; our extrapolation):**
  - Stratified domain objective-alignment & indicator SFT across all subject
    families and levels (20.8%)
  - Stratified A–Z vertical progression SFT across all families (12.5%)
  - Verifier-passed synthetic unit & annual plans over the local canonical
    domain index (12.5%)
  - Multi-turn tool-protocol trajectories locked to the exact production tool
    wire schema (12.5%)
  - Grounded canonical-decree QA + explicit *"not stated in the decree"*
    abstentions and validity-period scoping (10.0%)
- **~31.7% targeted base-model self-distilled replay (~3,800 rows;
  [SDFT](https://arxiv.org/abs/2402.13669), [SSR](https://arxiv.org/abs/2403.01244),
  [Spurious Forgetting](https://arxiv.org/abs/2501.13453)):**
  - JSON/tool calls including positive calls **and** no-call turns
    ([When2Call](https://arxiv.org/abs/2504.18851), 12.5%)
  - Strict format constraints, >=50% target language (9.2%)
  - Bidirectional abstention & RAG prompt-injection defense (7.5%,
    [Divide-Then-Align](https://arxiv.org/abs/2505.20871))
  - General regional Spanish chat anchor (2.5%)
- **Training configuration (`recipes/qwen36-hillclimb/sft_bf16_lora.yaml`):**
  - **Hardware gate:** Check `g7e.2xlarge` / `g7e.4xlarge` (1× 96 GB RTX PRO
    6000) availability in-region. If available, run `bf16` PEFT LoRA (`max_seq_length=8192`)
    and ablate adding Gated DeltaNet (`in_proj_qkv/z`, `out_proj`) +
    `shared_expert`. If unavailable, proceed immediately with verified
    `experts4bit-qlora` (`max_seq_length=4096`) rather than blocking SFT-1.
  - `r=16`, `alpha=32`, `lr=1e-4 -> 1e-5` cosine, 5% warmup, 1 epoch, effective
    batch `16`, `assistant_only_loss=True`, empty `<think>\n\n</think>` masked,
    `packing=False`, and a 500–800 row stratified `eval_dataset`.

### Stage 2 — Verifier-ranked iterative DPO + NLL anchor (`recipes/qwen36-hillclimb/dpo_nll_anchor.yaml`)
- 2 rounds of `1.5k–2.5k` pairs/round combining length-matched curated hard
  negatives with on-policy samples (`N=8`, temp `0.8–1.0`) ranked
  lexicographically by the 4 verifiers (`verify_tool_call` &rarr;
  `verify_format_and_eos` &rarr; `verify_citation` &rarr; bidirectional
  abstention &rarr; calibrated judge tie-break).
- Merged BF16 SFT checkpoint as base/ref with `precompute_ref_log_probs=True`,
  length-normalized `sigmoid + sft` (`rpo_alpha=1.0`), `lr in {5e-6, 1e-5}`,
  `beta in {0.05, 0.1}`, 1 epoch ([Tulu 3](https://arxiv.org/abs/2411.15124)),
  monitoring `logps/chosen` non-decreasing and safe-prompt over-refusal.

### Stage 3 — Immutable FP8 promotion & optional RLVR stretch
- Merge into pinned BF16 at dev-tuned `λ` &rarr; dynamic `[128, 128]` FP8 &rarr;
  verify Tier-1 parity (`fp8_cosine_sim >= 0.999`, `eos_clean_rate >= 0.98`,
  `think_tag_balanced_rate >= 0.98`) &rarr; gate with `scripts/eval_gate.py`
  (`dev - hidden <= 5 pts`) &rarr; bake immutable image for single-L40S vLLM
  serving (`recipes/qwen36-hillclimb/lambda_sweep_and_merge.md`).
- Treat macro-reward GRPO (~1k prompts at 4:3:3 difficulty) strictly as an
  optional stretch gated on 96 GB GPU availability and remaining DPO-2 headroom.
