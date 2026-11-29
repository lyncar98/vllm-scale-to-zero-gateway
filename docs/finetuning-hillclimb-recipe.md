# Fine-Tuning and Hillclimbing a Hybrid MoE (`Qwen3.6-35B-A3B`): Post-Mortem & Staged Recipe

This document records the post-mortem of our first proof-of-concept fine-tune of
`Qwen/Qwen3.6-35B-A3B`
([`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`](https://huggingface.co/ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora)),
the data-pipeline, trainer, and serving alignment gaps uncovered before moving
to our production domain (Chilean K–12 curriculum assistance), and the staged,
verifier-driven hillclimb recipe we built from those findings.

**Epistemic note:** Published findings cited below frequently come from adjacent
models (`Qwen3.5-35B-A3B` shares the same hybrid DeltaNet+GQA MoE family; several
forgetting, replay, and DPO studies evaluate 7–8B dense models). Numbers from our
own checkpoints, merge parity reports, and dataset audits are labeled as observed;
causal attributions awaiting the Stage-0 `λ`-sweep are framed accordingly, and
recipe shares/hyperparameters are labeled as our engineering extrapolations.

---

## 1. What actually happened in Run 1 (Travel PoC)

Run 1 was an end-to-end travel proof of concept validating 4-bit NF4 fused-MoE
QLoRA (`experts4bit-qlora >= 0.58`, `grouped_nf4`, `r=16`, `alpha=32`,
`lr=2e-4`, `max_seq_length=2048`, 1 epoch / 6,875 steps, ~48.3 wall-clock GPU
hours on NVIDIA RTX PRO 4500 Blackwell) and offline BF16/FP8 merge parity on a
55,000-row mixture:

- `50,000` rows (`90.9%`) from `latam-gpt/LatamGPT-Corpus-1.0` (Open Access /
  Orange release, rev `f29566d1...` — **0% CC-BY-NC**: 52.02% Apache-2.0, 37.82%
  CC0-1.0, 8.20% ODC-By v1.0, 1.68% CC-BY-4.0, remaining ~0.28% other/unlisted;
  CENIA's commercial threshold applies only to entities above $1B USD
  revenue/capital)
- `5,000` rows (`9.1%`) from `osunlp/TravelPlanner` (45 unique training plans
  repeated ~111× each)

### What worked (merge & FP8 parity verified)
The offline weight-merge and FP8 quantization path worked cleanly: all `240`
adapter tensors (`926,187,520` trainable parameters across `40` GQA projections
and `80` fused routed expert stacks) merged into pinned BF16 weights with
**`0.0` max BF16 merge rounding error**, BF16 SwiGLU cosine similarity
**`0.999996`**, and dynamic `[128, 128]` FP8 cosine similarity **`0.999021`**
(`KL = 4e-6`). Note carefully what this rules out: it rules out merge and FP8
quantization bugs, **not** 4-bit NF4 training dynamics or a learning rate
(`2e-4`) that was too aggressive.

### What broke — statistical honesty at tiny `n` vs. structural smoke alarms
Evaluated deterministically (`do_sample=False`, `enable_thinking=False`) against
the pinned base commit (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`):

| Metric / Suite | Base | Fine-tuned (v1) | Delta | Statistical audit (`scripts/eval_gate.py`) |
|---|---:|---:|---:|---|
| **Structural smoke: `eos_clean_rate` (`n=4`)** | *not logged* | **`0.25` (1/4)** | — | Candidate Wilson 95% CI `[4.6%, 69.9%]`; exact binomial `p = 3.2e-5` vs `>=98%` invariant (blocking smoke alarm; Stage 0 expands to `n>=150` paired) |
| **Structural smoke: `think_tag_balanced_rate` (`n=4`)** | *not logged* | **`0.50` (2/4)** | — | Candidate Wilson 95% CI `[15.0%, 85.0%]`; exact binomial `p = 2.4e-3` vs `>=98%` invariant |
| LATAM travel constraints (`n=12` scenarios) | `63.19%` | **`76.39%`** | **`+13.20`** | In-domain gain (partly reflects 111× plan repetition) |
| Multi-step travel budget arithmetic (`n=8`) | `37.50%` (3/8) | **`50.00%`** (4/8) | **`+12.50`** | Candidate Wilson 95% CI `[21.5%, 78.5%]`; exact McNemar `p = 1.00` |
| Unguided JSON tool-call schema (`n=8`) | `100.00%` (8/8) | `62.50%` (5/8) | `-37.50` | Fine-tuned pass-rate Wilson 95% CI `[30.6%, 86.3%]`; exact McNemar `p = 0.25` |
| Zero-shot abstention & RAG-injection (`n=8`) | `87.50%` (7/8) | `62.50%` (5/8) | `-25.00` | Fine-tuned pass-rate Wilson 95% CI `[30.6%, 86.3%]`; exact McNemar `p = 0.50` |
| Unguided strict format (`n=6`) | `100.00%` (6/6) | `33.33%` (2/6) | `-66.67` | Fine-tuned pass-rate Wilson 95% CI `[9.7%, 70.0%]`; exact McNemar `p = 0.125` |

Three statistical lessons came straight out of auditing these artifacts:

1. **Exact McNemar tests at `n = 6` to `8` are even less powered than normal approximations suggest.**
   For an exact two-sided McNemar test at `alpha = 0.05`, reaching `p < 0.05`
   requires at least **6 items flipping in the same direction** (`2 * 0.5^6 = 0.03125`;
   5 flips gives `p = 0.0625`). At `n = 8`, the smallest observable shift that
   can reach `p < 0.05` is **75.0 percentage points (6/8)**; at `n = 6`, **all 6
   items (100.0 percentage points)** must flip the same way. Individually, all
   four comparative suites had `p > 0.05`.
2. **Why `1/4` on `eos_clean_rate` is still a valid blocking smoke alarm — while still needing a paired `n >= 150` rerun.**
   Unlike comparative accuracy suites, clean EOS termination is a
   near-deterministic invariant (expected rate `>= 98%`). Under `p0 = 0.98`,
   observing `<= 1` clean stop out of `4` deterministic prompts has exact
   binomial probability `p = 3.2e-5` (Wilson 95% CI `[4.6%, 69.9%]`, upper bound
   far below 98%). That justifies halting release immediately, while Stage 0
   reruns paired base-vs-fine-tuned EOS/think-tag checks on `n >= 150` prompts
   so both models are compared head-to-head on the same prompt set.
3. **Most likely primary cause: 100% of all 55,000 training rows bypassed Qwen3.6's chat template.**
   Not just the 50,000 raw regional documents — even the 5,000 TravelPlanner
   rows were rendered as plain markdown (`### Query: ... ### Reference: ... ### Plan: ...`)
   without ChatML turn markers or `assistant_only_loss`. Combined with `lr = 2e-4`
   and no held-out `eval_dataset` (making `2.3777 -> 1.4426 -> 1.6532` single-step
   batch-8 training loss rather than validation loss), off-template training is
   the most likely primary driver of EOS termination failure — to be separated
   from step-size overshoot via the Stage-0 `λ`-sweep.

Run [`scripts/eval_gate.py`](../scripts/eval_gate.py) and
[`scripts/mix_audit.py --profile v1-poc`](../scripts/mix_audit.py) to reproduce
both audits locally without a GPU.

---

## 2. Four data & trainer bugs — plus one serving alignment gap — caught before Run 2

Before moving from the Travel PoC to our production domain (Chilean K–12
curriculum assistance), auditing our dataset exporters, trainer, and vLLM
serving manifests exposed four concrete code/data bugs and one serving
configuration gap:

1. **Bug — Silent SQL `LIMIT` truncation in dataset exporters:** Exporting
   progression paths with `ORDER BY family_key LIMIT 1000` silently cut off
   alphabetically partway through the catalog, leaving core subjects (Math,
   Language, History, English, Sciences) at **0% coverage** while row counts
   looked healthy; a `LIMIT 1500` objective export missed entire grade levels.
   Always stratify across all subject families (110 total; 109 with multi-grade
   progression paths) and levels, hold out whole strata for eval *before* export,
   and enforce stratum coverage in `scripts/mix_audit.py`.
2. **Bug — Single-template rigidity:** Every exported domain row shared one
   identical three-heading markdown layout, encouraging template memorization
   over conversational grounding. Diversify user requests and assistant styles
   while programmatically verifying verbatim objective codes and citations.
3. **Bug — Cartoon DPO negatives with a 3.4× length gap:** Inspecting our
   initial 500 DPO pairs revealed `chosen` averaging ~1,278 characters vs.
   `rejected` averaging ~373 characters across only 34 unique boilerplate stub
   strings. Replace them with **length-matched (`0.85×–1.15×`), plausible hard
   negatives** (cross-regime authority leaks, adjacent-level swaps, mismatched
   citations, plausible prose missing required indicators) and audit pairs via
   `scripts/mix_audit.py --dpo-jsonl ...`.
4. **Bug — DPO `deepcopy(model)` OOM on 35B models:** When no fresh PEFT
   `lora_config` is passed to `DPOTrainer`, standard paths fall back to
   `ref_model = deepcopy(model)` — an immediate OOM on a 35B checkpoint. Merge
   the SFT adapter into BF16, pass it as base/ref, enable
   `precompute_ref_log_probs=True`, raise `max_length` to `4096`, and use
   TRL's multi-loss form `loss_type=["sigmoid", "sft"]` with `loss_weights=[1.0, 1.0]`
   (**without** also setting `rpo_alpha`, which would double-count the NLL term;
   note that `"sft"` averages per-token NLL while length bias in the `"sigmoid"`
   preference term is controlled via length-matched pairs and optional `ld_alpha`).
5. **Serving alignment gap (in progress):** Because our serving architecture
   already mandates **immutable merged FP8 checkpoints baked into container
   images** (no live vLLM LoRA), live MoE/DeltaNet LoRA bugs are moot. The
   configuration updates to complete before Run 2 goes live are: (a) aligning
   thinking vs. non-thinking flags with training mode (`enable_thinking=False`
   without `--reasoning-parser qwen3` on fast tool-calling utility routes),
   (b) passing `--enable-auto-tool-choice --tool-call-parser qwen3_coder` and
   locking one production tool wire schema before generating synthetic tool
   trajectories, and (c) benchmarking removing `--enforce-eager` on L40S to
   recover CUDA-graph decode throughput.

---

## 3. The grounded, staged hillclimb recipe

The same four deterministic verifiers (citation/authority validity, strict tool
call schema, unit/year plan constraints, and format/EOS cleanliness) do **four
jobs**: filter synthetic SFT rows, rank on-policy DPO pairs, supply optional
GRPO rewards, and gate releases.

### Stage 0 — Triage & powered evaluation
- Run a cheap **merge-time `λ`-sweep** (`λ in {1.0, 0.7, 0.5, 0.3}`, scaling
  `scaling = (alpha / r) * λ` inside the offline BF16/FP8 merger) on the v1
  adapter to separate step-size overshoot (`lr=2e-4`) from off-format training
  damage ([arXiv:2412.19512](https://arxiv.org/abs/2412.19512)).
- Expand paired regression guardrails — **including paired base-vs-candidate
  EOS and think-tag checks** — to **`n >= 150` paired items** each
  (`scripts/eval_gate.py --plan-mde 0.10 --discordant-rate 0.20` &rarr;
  `n >= 150`; 5-pt shifts require `306–621`), and split held-out domain evals
  into a **dev set** (100–150 items used for tuning `λ` and hyperparameters) and
  a **hidden test set** (300+ items untouched during tuning), gating on the
  **95% CI of the `dev − hidden` gap** (requiring both `dev − hidden > 5 pts`
  and the gap's 95% CI excluding zero, or `> 10 pts` / ~2 SEs when sample sizes
  are omitted, so random ~5-pt sampling noise on 125 vs. 300 items doesn't
  falsely fire).

### Stage 1 — Rebuilt SFT mixture (`~12,000` rows, 100% official chat template)
Drop both raw `LatamGPT-Corpus-1.0` (for alignment & license-hygiene reasons)
and `TravelPlanner` (PoC-only; zero value for domain education tasks):

- **~68.3% stratified domain data (~8,200 rows; our extrapolation):**
  - Stratified domain objective-alignment & indicator SFT across all 110 subject
    families and all grade levels (20.8%)
  - Stratified A–Z vertical progression SFT across all 109 multi-grade
    progression families (1 of 110 families is single-grade; 12.5%)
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
    `shared_expert`. If unavailable, proceed immediately with `experts4bit-qlora`
    (`max_seq_length=4096`) rather than blocking SFT-1.
  - `r=16`, `alpha=32`, `lr=1e-4 -> 1e-5` cosine, 5% warmup, 1 epoch, effective
    batch `16`, `assistant_only_loss=True`, empty `<think>\n\n</think>` masked,
    `packing=False`, and a 500–800 row stratified `eval_dataset`.

### Stage 2 — Verifier-ranked iterative DPO + NLL anchor (`recipes/qwen36-hillclimb/dpo_nll_anchor.yaml`)
- 2 rounds of `1.5k–2.5k` pairs/round combining length-matched curated hard
  negatives with on-policy samples (`N=8`, temp `0.8–1.0`) ranked
  lexicographically by the 4 verifiers (`verify_tool_call` &rarr;
  `verify_format_and_eos` &rarr; `verify_citation` &rarr; bidirectional
  abstention &rarr; calibrated judge tie-break with Cohen's κ >= 0.6).
- Merged BF16 SFT checkpoint as base/ref with `precompute_ref_log_probs=True`,
  TRL `loss_type=["sigmoid", "sft"]` + `loss_weights=[1.0, 1.0]` (`rpo_alpha=None`,
  so the per-token NLL anchor is counted once; optional `ld_alpha` on the
  preference term), `lr in {5e-6, 1e-5}`, `beta in {0.05, 0.1}`, 1 epoch
  ([Tulu 3](https://arxiv.org/abs/2411.15124)), monitoring `logps/chosen`
  non-decreasing and safe-prompt over-refusal.

### Stage 3 — Immutable FP8 promotion & optional RLVR stretch
- Merge into pinned BF16 at dev-tuned `λ` &rarr; dynamic `[128, 128]` FP8 &rarr;
  verify Tier-1 parity (`fp8_cosine_sim >= 0.999`, paired `n>=150`
  `eos_clean_rate >= 0.98`, `think_tag_balanced_rate >= 0.98`) &rarr; gate with
  `scripts/eval_gate.py` (CI-gated Goodhart monitor on `dev - hidden`) &rarr; bake immutable image
  for single-L40S vLLM serving (`recipes/qwen36-hillclimb/lambda_sweep_and_merge.md`).
- Treat macro-reward GRPO (~1k prompts at 4:3:3 difficulty) strictly as an
  optional stretch gated on 96 GB GPU availability and remaining DPO-2 headroom.
