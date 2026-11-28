# Adapter λ-Sweep, Merging, and FP8 Serving Runbook

Serving a fine-tuned hybrid MoE (`Qwen3.6-35B-A3B`: 30 Gated DeltaNet layers +
10 GQA layers + 256 routed experts + 1 shared expert) on a single 48 GB L40S
(`44.99 GiB` physical VRAM) introduces two practical choices: **how strongly to
apply the adapter delta (`λ`)** and **whether to serve live LoRA or a merged
FP8 checkpoint**.

## 1. Cheap triage first: post-hoc λ-sweep (WiSE-FT-style interpolation)

For a LoRA adapter `W = W_0 + (alpha / r) * B A`, scaling the adapter weight by
`λ in {1.0, 0.8, 0.7, 0.6, 0.5, 0.4}` linearly interpolates between the pinned
base checkpoint (`λ = 0.0`) and the full fine-tune (`λ = 1.0`).

Why run a λ-sweep before retraining or shipping:

1. **Separates "too much delta" from "wrong-format data".** If pulling `λ` down
   to `0.6–0.7` restores JSON/format/abstention while preserving domain gains,
   part of the regression was step-size overshoot. If the `λ` required to
   restore format erases the domain gain, the root cause is the training data
   mixture and cannot be tuned away post-hoc.
2. **Selects the Pareto knee on `dev`.** Always pick `λ` on the dev split and
   verify on the held-out test split before deployment.

## 2. Why we default to merged FP8 on vLLM (with live LoRA as an A/B test)

Current vLLM (`>= 0.19`) supports fused-MoE LoRA, including `Qwen3.6-35B-A3B`.
However, two documented serving failure modes argue for keeping a **merged FP8**
artifact as the default production path:

- **MoE backend assertions:** On earlier vLLM releases (e.g., 0.17.0), Qwen3.5
  MoE LoRA asserted when FlashInfer experts were auto-selected instead of the
  Triton MoE kernel.
- **DeltaNet-LoRA runaway generation:** On vLLM 0.23.0, community reports showed
  Qwen3.5/3.6 adapters targeting Gated DeltaNet `in_proj_*` + `out_proj` could
  fail to terminate cleanly when served as live `base + LoRA`, while behaving
  normally once merged into the base weights.
- **Per-expert LoRA decode overhead:** Evaluating a LoRA GEMM across active
  routed experts at every layer can add decode latency relative to merged
  weights. Benchmark both artifacts against your throughput floor (e.g., `>= 50`
  tok/s) on the target GPU before committing to live multi-adapter serving.

## 3. Merging checklist (BF16 first, then FP8)

Never merge a LoRA adapter into dequantized 4-bit NF4 weights for production
serving:

1. **Verify adapter tensor hygiene:** Confirm no MoE router, `shared_expert_gate`,
   or unintended DeltaNet decay-gate weights (`in_proj_a`, `in_proj_b`) were
   modified.
2. **Merge into pinned BF16 base weights** (`Qwen/Qwen3.6-35B-A3B` at the exact
   commit SHA) with the selected `λ` scaling applied at merge time.
3. **Verify merge parity:** Run deterministic SwiGLU / logit cosine-similarity
   and KL-divergence checks between `base + scaled LoRA` and the merged BF16
   checkpoint.
4. **Quantize merged BF16 -> dynamic `[128, 128]` block-scaled FP8** (e.g., via
   `llm-compressor` or your FP8 quantizer), and re-run parity checks against the
   merged BF16 artifact.
5. **Evaluate the exact deployed FP8 artifact** on the full paired evaluation
   gate (`scripts/eval_gate.py`) — reporting JSON tool-call accuracy both **with**
   and **without** vLLM guided decoding (`response_format` / `guided_json`).
6. **Bake the pinned FP8 artifact** into `model-server/Dockerfile` and serve on
   `g6e.2xlarge` with `--language-model-only --max-num-seqs 16
   --tool-call-parser qwen3_coder --reasoning-parser qwen3`.
