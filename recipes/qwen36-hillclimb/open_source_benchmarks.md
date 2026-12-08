# Open-Source Benchmark & Powered Paired-Gate Recipe (Part 5)

Reproducible evaluation suite for comparing a pinned base checkpoint (e.g., `Qwen/Qwen3.6-35B-A3B`) against a fine-tuned FP8 or BF16 candidate on standard open-source benchmarks plus a powered (`n >= 150`) paired structural gate.

## 1. Standard Open-Source Benchmarks (`lm-evaluation-harness`)

Run identically against both the base and fine-tuned OpenAI-compatible vLLM endpoints (greedy `temperature=0`, `enable_thinking=False` for non-thinking routes):

```bash
pip install "lm-eval[api,ifeval]>=0.4.7"

# Base model
lm_eval --model local-chat-completions \
  --model_args model=Qwen/Qwen3.6-35B-A3B,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=8,tokenized_requests=False \
  --tasks ifeval,gsm8k,mgsm_direct_es,global_mmlu_full_es \
  --apply_chat_template \
  --gen_kwargs temperature=0,max_gen_toks=1024 \
  --output_path results/base_lm_eval.json

# Fine-tuned candidate
lm_eval --model local-chat-completions \
  --model_args model=candidate-fp8,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=8,tokenized_requests=False \
  --tasks ifeval,gsm8k,mgsm_direct_es,global_mmlu_full_es \
  --apply_chat_template \
  --gen_kwargs temperature=0,max_gen_toks=1024 \
  --output_path results/candidate_lm_eval.json
```

### Benchmark Coverage

| Suite | Task Name | Size | What It Proves |
|---|---|---:|---|
| Instruction & Format Following | `ifeval` (prompt-level strict & loose) | 541 | Eliminates small-sample blindness; verifies ChatML + replay fixed format collapse. |
| Arithmetic & Multi-Step Reasoning | `gsm8k` | 1,319 | Verifies zero math/reasoning regression vs. base. |
| Spanish Reasoning Retention | `mgsm_direct_es` | 250 | Verifies Spanish multi-step reasoning retention. |
| Spanish General Knowledge | `global_mmlu_full_es` | 14,042 | Verifies zero catastrophic forgetting across broad Spanish knowledge. |
| Tool-Calling & Restraint | BFCL v3 (`gorilla-llm/berkeley-function-call-leaderboard`) | ~200–400 | Industry-standard AST tool-calling & irrelevance (`When2Call`) restraint. |
| Safety / Over-Refusal | XSTest | 450 | Verifies refusal boundaries without false-positive over-refusal. |

## 2. Powered `n >= 150` Paired Structural & Domain Gate

1. Audit the SFT training mixture before training:

```bash
python scripts/lautum_eval_kit.py audit-sft --train-jsonl train.jsonl
```

2. Score paired base-vs-candidate generations (`n >= 150` from your held-out `eval_dev.jsonl`, `max_new_tokens >= 1024`) with exact two-sided McNemar p-values and Wilson 95% CIs:

```bash
python scripts/lautum_eval_kit.py score-paired --input-json paired_eval_n150.json
```

3. Run the release gate combining Tier-1 merge parity, Tier-5 decontamination/PII, and the powered paired structural gate:

```bash
python scripts/lautum_eval_kit.py check-release \
  --parity-json parity_report.json \
  --prepublish-json eval_prepublish_report.json \
  --paired-json paired_eval_n150.json \
  --min-eos-rate 0.98
```
