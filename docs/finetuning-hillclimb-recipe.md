# Fine-Tuning and Hillclimbing a Hybrid MoE (`Qwen3.6-35B-A3B`): Post-Mortem & Staged Recipe

This document records the post-mortem of our first domain fine-tune of
`Qwen/Qwen3.6-35B-A3B`
([`ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora`](https://huggingface.co/ChatLPO/qwen36-35b-a3b-travel-latam-mixed-qlora))
and the staged, verifier-driven hillclimb recipe that came out of it.

**Epistemic note:** Published results cited below often come from adjacent
architectures (`Qwen3.5-35B-A3B` shares the same hybrid DeltaNet+GQA MoE class;
several forgetting, replay, and DPO papers evaluate 7–8B dense models). Where a
number, target share, or hyperparameter choice is **our engineering
extrapolation** rather than a published result, it is labeled explicitly.

---

## 1. What happened in Run 1 (`qwen36-35b-a3b-travel-latam-mixed-qlora`)

Our first fine-tuning run tested whether we could fine-tune `Qwen3.6-35B-A3B`
end to end on a single 32 GB GPU (`NVIDIA RTX PRO 4500 Blackwell`) using 4-bit
NF4 fused-MoE QLoRA (`r=16`, `alpha=32`, `lr=2e-4`, `max_seq_length=2048`, 1
epoch / 6,875 steps, ~48.3 GPU hours) on a 55,000-row mixture:

- `50,000` rows (`90.9%`) from `latam-gpt/LatamGPT-Corpus-1.0` (plain-text
  regional documents without chat-template wrappers)
- `5,000` rows (`9.1%`) from `osunlp/TravelPlanner` (oversampled from 45 unique
  training plans, ~111× per plan)

Evaluated deterministically (`do_sample=False`, `enable_thinking=False`) against
the exact pinned base commit (`345d467b117d1fd5eda9b879a5988de9ae5f47a7`):

| Suite | Base | Fine-tuned (v1) | Delta | Statistical audit (`scripts/eval_gate.py`) |
|---|---:|---:|---:|---|
| Multilingual LATAM travel constraints (`n=12` scenarios) | `63.19%` | **`76.39%`** | **`+13.20`** | Multi-constraint pass rate gain (partly reflects repeated plan structure) |
| Multi-step travel budget arithmetic (`n=8`) | `37.50%` (3/8) | **`50.00%`** (4/8) | **`+12.50`** | Directional only (`n=8`) |
| Unguided JSON tool-call schema (`n=8`) | `100.00%` (8/8) | `62.50%` (5/8) | `-37.50` | Wilson 95% CI `[30.6%, 86.3%]`; exact McNemar `p = 0.25` (underpowered) |
| Zero-shot abstention & RAG-injection defense (`n=8`) | `87.50%` (7/8) | `62.50%` (5/8) | `-25.00` | Wilson 95% CI `[30.6%, 86.3%]`; exact McNemar `p = 0.50` (underpowered) |
| Unguided strict format (`IFEval`-style) | `100.00%` | `33.33%` | `-66.67` | Prompt-level `n=6` (`6/6 -> 2/6`): `p = 0.125`; 12 constraint checks (`12/12 -> 4/12`): unclustered `p = 0.0078` |

Run [`scripts/eval_gate.py`](../scripts/eval_gate.py) and
[`scripts/mix_audit.py --profile v1-failed`](../scripts/mix_audit.py) to
reproduce both audits locally without a GPU.

---

## 2. Root-cause diagnosis: data composition + measurement noise

The primary failure was **alignment-level ("spurious") forgetting caused by
off-format data**, compounded by a licensing blocker and underpowered suites:

1. **90.9% raw un-templated text.** Continued pretraining on raw documents
   degrades instruction/prompting ability, whereas converting raw text into
   grounded reading-comprehension QA and mixing with instructions recovers it
   ([AdaptLLM, arXiv:2309.09530](https://arxiv.org/abs/2309.09530);
   [Instruction Pre-Training, arXiv:2406.14491](https://arxiv.org/abs/2406.14491)).
   Post-fine-tune drops mostly reflect lost task alignment rather than erased
   knowledge: 20% targeted replay restored old-task accuracy from `11.2%` to
   `76.9%` ([Spurious Forgetting, arXiv:2501.13453](https://arxiv.org/abs/2501.13453)).
   Meanwhile, LoRA is an inefficient vehicle for raw continued pretraining
   ([Biderman et al., arXiv:2405.09673](https://arxiv.org/abs/2405.09673)).
2. **Commercial license blocker in the raw corpus.** `LatamGPT-Corpus-1.0` is
   majority `CC-BY-NC-4.0` / research-only (`~81.9%` non-commercial, `76.6%`
   Portuguese vs. `22.9%` Spanish, with commercial use requiring written
   authorization from CENIA). Any adapter trained on it cannot ship in a
   commercial product.
3. **111× plan duplication.** Repeating a small subset ~100× degrades effective
   model capacity ([Hernandez et al., Anthropic](https://www.anthropic.com/research/scaling-laws-and-interpretability-of-learning-from-repeated-data)),
   while unique synthetic samples outperform repeated epochs at the same token
   budget ([arXiv:2510.11842](https://arxiv.org/abs/2510.11842)).
4. **NF4 QLoRA + skipped hybrid layers.** Unsloth warns against 4-bit NF4 QLoRA
   on 256-expert MoEs like `Qwen3.5/3.6-35B-A3B` and recommends bf16 LoRA
   (~74 GB VRAM). Our v1 adapter also skipped the 30 Gated DeltaNet layers'
   projections and the shared expert.
5. **Underpowered 8-item regression probes.** At `n=8`, two of the three
   observed drops (`p = 0.25` and `p = 0.50`) are statistically
   indistinguishable from sampling noise under [Miller's paired-SE framework](https://arxiv.org/abs/2411.00640).
   We treat all three as real because they match the spurious-forgetting
   signature, but we cannot prove a fix until suites reach `n >= 150` paired
   items.

---

## 3. The staged hillclimb recipe (reusable across domains)

The same programmatic verifiers do **four jobs**: filter synthetic SFT rows,
rank on-policy DPO pairs, supply optional GRPO rewards, and gate releases.

### Stage 0 — Triage & measurement foundation

1. **Expand regression suites to `>= 150` paired items** (run
   `scripts/eval_gate.py --plan-mde 0.10 --discordant-rate 0.20` &rarr;
   `n >= 150`; a 5-point shift requires `306–620` items). Report paired SEs,
   clustered SEs when checks share prompts, and Cohen's κ (`>= 0.6`) rather than
   raw agreement for any LLM rubric judge.
2. **Run a post-hoc λ-sweep** on any existing adapter
   (`λ in {1.0, 0.8, 0.7, 0.6, 0.5, 0.4}`) to separate step-size overshoot from
   data-format damage ([arXiv:2412.19512](https://arxiv.org/abs/2412.19512)).
3. **Audit the training mix before burning GPU hours** with
   `scripts/mix_audit.py` (commercial licenses, `0%` raw text, `<= 3x`
   repetition, `>= 20%` targeted replay, zero train/eval overlap).

### Stage 1 — Clean bf16 LoRA SFT (`recipes/qwen36-hillclimb/sft_bf16_lora.yaml`)

- **Data (~11–12k unique chat-templated rows; shares are our extrapolation):**
  - `~57%` domain-grounded SFT: validity-scoped domain QA with explicit
    source/date citations, multi-step progression data, verifier-passed
    synthetic long-horizon plans, agent tool-protocol trajectories, and
    reading-comprehension QA converted from canonical public documents
    (including deliberate *"the document does not state this"* abstentions).
  - `~7%` unique, evaluator-verified synthetic planning trajectories (deduped by
    exact constraint tuple against validation/test sets).
  - `~36%` **base-model self-distilled replay** filtered by programmatic
    verifiers ([SDFT, arXiv:2402.13669](https://arxiv.org/abs/2402.13669);
    [SSR, arXiv:2403.01244](https://arxiv.org/abs/2403.01244)):
    - JSON/tool calls (positive calls **and** no-call turns, per
      [When2Call, arXiv:2504.18851](https://arxiv.org/abs/2504.18851))
    - Strict format constraints in the target language(s)
    - Bidirectional abstention & RAG prompt-injection defense (abstain when
      unsupported; answer when supported, per
      [Divide-Then-Align, arXiv:2505.20871](https://arxiv.org/abs/2505.20871))
- **Training configuration:**
  - `bf16` LoRA on a 96 GB GPU (e.g., AWS `g7e.2xlarge` / `g7e.4xlarge`),
    `r=16`, `alpha=32`, `lr=1e-4 -> 1e-5` cosine, 5% warmup, 1 epoch, effective
    batch `~16`, `max_seq_length=8192`, `router_aux_loss_coef` `0` or `1e-6`.
  - Adapt full-attention (`q/k/v/o_proj`), Gated DeltaNet (`in_proj_qkv`,
    `in_proj_z`, `out_proj` — run an on/off ablation), routed experts, and the
    shared expert; freeze the router, `shared_expert_gate`, and DeltaNet decay
    gates (`in_proj_a`, `in_proj_b`).
  - Render strictly through the official chat template with
    `enable_thinking=False`, Qwen3-Coder XML tools, empty `<think>` masked, loss
    on all assistant turns (including tool calls), and pack **only** if the
    trainer passes `cu_seqlens` into Gated DeltaNet kernels.

### Stage 2 — Iterative verifier-ranked DPO + NLL anchor (`recipes/qwen36-hillclimb/dpo_nll_anchor.yaml`)

- Vanilla DPO on near-identical citation/grounding triplets triggers
  **likelihood displacement** ([Razin et al., arXiv:2410.08847](https://arxiv.org/abs/2410.08847);
  [DPOP, arXiv:2402.13228](https://arxiv.org/abs/2402.13228)).
- Use length-normalized `sigmoid + sft` (`rpo_alpha=1.0`,
  [Iterative RPO, arXiv:2404.19733](https://arxiv.org/abs/2404.19733)), 1 epoch
  ([Tulu 3, arXiv:2411.15124](https://arxiv.org/abs/2411.15124)), LoRA LR
  `5e-6–1e-5` (our extrapolation), `1.5k–3k` pairs per round across 2–3 rounds.
- Merge the previous round into bf16 as both policy init and reference
  (`precompute_ref_log_probs=True`), sample `N=8–16` on-policy completions via
  vLLM, rank lexicographically (JSON -> format -> canonical citation/authority
  -> abstention/injection -> calibrated rubric tie-break), and monitor
  `logps/chosen` and safe-prompt over-refusal (e.g., XSTest).

### Stage 3 (Optional Stretch) — Macro-reward GRPO

- Run only after DPO stabilizes: ~1,000 constraint-planning prompts at a `4:3:3`
  easy/medium/hard mix with a **macro** schema-gated all-constraints-pass reward
  ([Planner-R1, arXiv:2509.25779](https://arxiv.org/abs/2509.25779);
  [arXiv:2603.21972](https://arxiv.org/abs/2603.21972)), LoRA LR `~5e-5`,
  frequent checkpoints, and immediate stop on reward collapse or guardrail
  breach.

### Stage 4 — Serve merged FP8 & gate every release

- Run `λ`-sweep, merge into bf16, quantize to dynamic `[128, 128]` FP8, verify
  SwiGLU parity, and evaluate the exact deployed FP8 artifact with and without
  vLLM guided decoding (`recipes/qwen36-hillclimb/lambda_sweep_and_merge.md`).
- Adopt a candidate **only** when `scripts/eval_gate.py` returns
  `ADOPT_CANDIDATE`: target paired 95% CI excludes zero, no guardrail drops past
  its allowed margin, and the dev-vs-hidden Goodhart gap stays `<= 5` points.
