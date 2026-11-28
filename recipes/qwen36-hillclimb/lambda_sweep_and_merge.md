# Adapter λ-Sweep, BF16-to-FP8 Merging, and Single-L40S vLLM Serving Runbook

Our serving architecture mandates **immutable merged FP8 checkpoints baked into
container images** rather than dynamic vLLM LoRA loading. That eliminates live
MoE/DeltaNet LoRA runtime risks and per-expert adapter GEMM overhead while
preserving a clean audit trail from container digest back to pinned weights.

## 1. Cheap triage first: merge-time λ-sweep (zero retraining compute)

Whether an adapter uses standard PEFT (`adapter_config.json`) or a custom
fused-MoE 4-bit adapter format (e.g., `experts4bit-qlora`), you can run a
WiSE-FT-style interpolation sweep at **merge time** by scaling the adapter
multiplier `scaling = (alpha / r) * λ` across `λ in {1.0, 0.7, 0.5, 0.3}`:

- **What it tells you:** If lowering `λ` restores `eos_clean_rate`, balanced
  `<think>` tags, and strict formatting while retaining domain gains, part of
  the drop was step-size overshoot. If the `λ` needed to restore formatting
  erases the domain gain, the fix belongs in the data mixture and template.
- **Always pick `λ` on the `dev` split** and verify on the held-out test split.

## 2. BF16 merge -> block-scaled FP8 quantization -> parity + structural gate

Never merge directly into 4-bit weights for serving:

1. **Verify adapter tensor hygiene:** Confirm no MoE router, `shared_expert_gate`,
   or DeltaNet decay gates (`in_proj_a`, `in_proj_b`) were modified.
2. **Merge into pinned BF16 base weights** (`Qwen/Qwen3.6-35B-A3B` at the exact
   commit SHA) with the selected `λ`. Verify BF16 merge parity (in our v1 PoC,
   all 240 adapter tensors merged with `0.0` max rounding error and `0.999996`
   BF16 SwiGLU cosine similarity).
3. **Quantize merged BF16 -> dynamic `[128, 128]` block-scaled FP8** and check
   FP8 SwiGLU cosine similarity (`>= 0.999`; v1 achieved `0.999021`, `KL=4e-6`).
4. **Promote structural smoke tests to hard blockers:** Before baking an image
   or publishing a checkpoint, enforce **`eos_clean_rate >= 0.98`** and
   **`think_tag_balanced_rate >= 0.98`** via `scripts/eval_gate.py`. High cosine
   similarity verifies *math parity* of the merge, not *behavioral health* of
   the underlying adapter (our v1 PoC passed cosine parity at `0.999021` while
   failing `eos_clean_rate` at `0.25`).

## 3. Single-L40S vLLM serving checklist (`g6e.2xlarge`, `44.99 GiB` physical VRAM)

1. **Match serving parser flags to training mode:**
   - **Non-thinking tool-calling utility route (recommended for fast resolvers):**
     pass `--enable-auto-tool-choice --tool-call-parser qwen3_coder`, omit
     `--reasoning-parser qwen3` (or enforce `enable_thinking: false` at the
     gateway/client), and lock synthetic training trajectories to the exact
     production tool wire schema (including strict nullable optional fields).
   - **Reasoning chat route:** if `--reasoning-parser qwen3` is active and the
     application streams reasoning deltas, keep thinking traces in that route's
     SFT mix rather than training non-thinking only.
2. **Benchmark removing `--enforce-eager` on L40S:** Running `--enforce-eager`
   disables CUDA graphs and materially reduces decode tokens/sec. Benchmark
   enabling CUDA graphs (or piecewise graph capture) alongside a tuned
   `--max-model-len` (e.g., `49152`–`65536`) against your throughput floor
   (`>= 50 tok/s`).
3. **Report JSON tool-call accuracy both unguided and with guided decoding:**
   vLLM structured decoding (`response_format` / `guided_json`) fixes JSON
   syntax, not wrong arguments or a wrong decision about whether to call a tool.
