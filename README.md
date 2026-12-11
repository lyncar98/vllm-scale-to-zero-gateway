# vLLM Scale-to-Zero Gateway

A starter kit for self-hosted LLM inference on EKS: a thin, private gateway
in front of a [vLLM](https://github.com/vllm-project/vllm) model server, a
scale-to-zero GPU node pool, a physical-memory-reconciled hybrid KV & prefix-cache
sizer, and the Terraform + Kubernetes manifests to run it in production.

[![CI](https://github.com/lyncar98/vllm-scale-to-zero-gateway/actions/workflows/gateway.yml/badge.svg)](https://github.com/lyncar98/vllm-scale-to-zero-gateway/actions/workflows/gateway.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-ChatLPO%2Fqwen36--chile--sft--v3--nvfp4-yellow)](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4)

This is a working reference extracted from a real curriculum-intelligence platform
(ChatLPO / Lautum) built under the **AWS Startups Custom-Model Inference Fellowship**,
building on the public AWS EKS benchmarking reference
([`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool)).

> **Logical boundary (`v0.4.0`):** This repository owns **self-hosted serving, scale-to-zero EKS/Karpenter/KEDA infrastructure, hybrid KV/prefix-cache sizing, and OpenAI-compatible serving benchmarks**.
> Post-training dataset auditing (`mix_audit.py`), QLoRA/DPO recipes, NVIDIA ModelOpt `NVFP4` quantization, and paired statistical release gates (`eval_gate.py`) live in their dedicated companion repository: **[`lyncar98/hybrid-moe-posttraining`](https://github.com/lyncar98/hybrid-moe-posttraining)**.

**Companion series & related AWS infrastructure writing:**
1. [“Plan My Whole Year”: The Request That Made Us Build Our Own Model](https://medium.com/@lyndon.carlson/plan-my-whole-year-the-request-that-made-us-build-our-own-model-18d82c57751a)
2. [Before Our First Token: Building Inference That’s Safe to Turn On](https://medium.com/@lyndon.carlson/before-our-first-token-building-inference-thats-safe-to-turn-on-dfa3d7df6a40)
3. [The Agent Is the Workload: Sizing Qwen3.6 for Real Agent Tasks](https://medium.com/@lyndon.carlson/the-agent-is-the-workload-sizing-qwen3-6-for-real-agent-tasks-93b70093c886)
4. [We fine-tuned a 35B model and it forgot how to stop talking](https://medium.com/@lyndon.carlson/we-fine-tuned-a-35b-model-and-it-forgot-how-to-stop-talking-990a0e2edcc4)
5. [It Stops Talking Now: Fixing a 35B Fine-Tune, and Five Ways Our Benchmarks Lied](https://github.com/lyncar98/hybrid-moe-posttraining/blob/main/docs/part5-blackwell-nvfp4-curriculum-engine.md)
- *AWS foundation & FinOps prequel:* [Migrate First, Optimize Second: How Our AWS Migration Paid Off Early](https://medium.com/@lyndon.carlson/migrate-first-optimize-second-how-our-aws-migration-paid-off-early-63403bc57c4d)

```text
caller ──▶ [internal NLB] ──▶ inference gateway ──▶ vLLM model server (Blackwell NVFP4 or L40S FP8)
             authenticates callers    served-name routing · 503 warming · content-free metering
```

---

## What's new in v0.4.0

1. **Single-GPU NVIDIA Blackwell SM120 (`g7.2xlarge`, 32 GiB, `$2.52/hr`) + `vLLM v0.34.0` ModelOpt `NVFP4` profile**
   ([`k8s/model-server-blackwell-nvfp4.yaml`](k8s/model-server-blackwell-nvfp4.yaml),
   [`k8s/autoscaling/karpenter-nodepool-g7-blackwell.yaml`](k8s/autoscaling/karpenter-nodepool-g7-blackwell.yaml)):
   - Serves [`ChatLPO/qwen36-chile-sft-v3-nvfp4`](https://huggingface.co/ChatLPO/qwen36-chile-sft-v3-nvfp4) (`21.81 GiB` `W4A16_NVFP4` MoE + `FP8` attention + `FP8` KV cache) via SM120 **Marlin** FP4 kernels (`--moe-backend marlin`) and **FlashInfer TRT-LLM XQA** attention (`--attention-backend FLASHINFER --attention-config '{"use_trtllm_attention":true}'`), adapted from [`aws-samples/sample-eks-inference-benchmarking-tool`](https://github.com/aws-samples/sample-eks-inference-benchmarking-tool).
   - Replaces 35+ GiB baked container images with an `initContainer` that syncs immutable weights from S3 onto the node's `AL2023` `RAID0` local NVMe instance store in **`25.0 seconds`** (`~872 MiB/s`), paired with `FastImagePull: true`.
   - Measured single-burst throughput on 1× `g7.2xlarge`: **`190.5 tok/s`** single-stream (`154 ms` TTFT), **`700.6 tok/s`** at `c=8` (`835 ms` median / `1.10s` max TTFT), and **`1,300.5 tok/s`** at `c=32` (**`$0.538 / 1M` output tokens**, `0` KV preemptions; `-2.7%` vs. the `1,336.2 tok/s` `nvidia/Qwen3.6-35B-A3B-NVFP4` `W4A4` baseline in `aws-samples/sample-eks-inference-benchmarking-tool`, reflecting both `W4A16_NVFP4` vs. `W4A4` kernels and `--enable-prefix-caching` kept ON).
   - Marginal GPU economics tied back to *end-to-end 7-call task* quality (`compute_cost_per_successful_task`, `compute_compound_task_pass_rate`): across **`n = 64` live end-to-end 7-call workflows (`16` held-out courses × `4` variants = `448` calls)**, **`45 / 64 = 70.31%`** succeeded as teacher-usable annual + 6-unit plans (`5 / 16` courses passed all 4 variants, 16-course cluster 95% CI `[56.4%, 84.3%]`; `445 / 448 = 99.33%` per-call clean EOS, with the 3 non-EOS calls hitting `2,600`/`3,200`-token `max_tokens` caps; `98.44%` zero cross-grade/regime leaks), yielding **`$0.0130` (`~$0.013`) marginal GPU cost per successful interactive teacher task** (`13.05s` mean, `$0.00914` raw) and **`$0.0079` (`~$0.008`) batched** (`7.97s/course`, `$0.00558` raw; excluding the `$60.48/day` fixed floor of 1 always-warm `g7.2xlarge` pod).
   - Cold-boot & shared-queue fleet accounting on `g7.2xlarge`: **`25.0s`** S3&rarr;NVMe sync + **`8.2s`** shard load + **`159.8s`** first-boot Torch Inductor / FlashInfer / 51 CUDA graph capture = **`193.0s` pod cold boot** on a running node (`+~90s` Karpenter EC2 provisioning = **`~283s`** when scaling `0` &rarr; `N`). Under a shared work queue (`estimate_fleet_batch_wall_time`), `1` always-warm baseline pod drains 36+ of 40 courses before Karpenter cold nodes come ready (`288.6s` tie vs. `288.6s` single pod; `207.7s` on warm EC2 nodes vs. `24.1s` pre-warmed 16-pod fleet) — showing reactive scale-out buys little to nothing for a single 40-course school batch.
2. **Reconciled physical vLLM KV capacity + `512`-token Hybrid GatedDeltaNet prefix-cache checkpoint planner** ([`scripts/size_kv_cache.py`](scripts/size_kv_cache.py)):
   - Resolves the #1 open limitation from `v0.2`/`v0.3`: reconciles modeled KV estimates against live `vLLM 0.34.0` startup logs on 32 GiB Blackwell (`187,785` physical FP8 KV cache tokens at `--gpu-memory-utilization 0.90`, `--max-num-seqs 32` — fitting `48K`, `96K`, and Qwen's `128K` context target on a single 32 GiB GPU, while production serving caps `--max-model-len 8192` because the 7-call curriculum fan-out keeps every prompt `<8K` tokens).
   - Adds `--prefix-tokens` (`plan_hybrid_prefix_cache_alignment`): models the **`512`-token (`4 × block_size=128`) recurrent state checkpoint boundary** across `Qwen3.6-35B-A3B`'s 30 GatedDeltaNet linear-attention layers, explaining why `< 512`-token system prompts silently get **`0.0%` prefix-cache hits** while `>= 2,048`-token aligned prefixes reach **`87.6%` cache hits and `99 ms` TTFT**.
3. **Zero-dependency OpenAI-compatible serving benchmark & shared-queue fleet CLI** ([`scripts/benchmark_vllm_serving.py`](scripts/benchmark_vllm_serving.py)):
   - Streams concurrent SSE `/v1/chat/completions` sweeps (`c = 1, 8, 32, ...`) while enforcing **`n >= 100` sample-size discipline** (`summarize_latencies` suppresses bogus `p99` values on `n = 1..64` bursts in favor of median/max unless `--min-requests 100` is run).
   - Includes `audit_baseline_comparability()` (catching cross-checkpoint or output-length mismatches such as `1,250` vs. `2,500` output tokens, and documenting `c=64`'s `51` peak `vllm:num_requests_waiting` reading during the `--max-num-batched-tokens 8192` chunked-prefill admission ramp before settling at `32` running / `32` waiting), `compute_cost_per_successful_task()`, and shared-queue `estimate_fleet_batch_wall_time()`.
4. **Clean repository boundary split:**
   - Extracted post-training mixture auditing, ModelOpt NVFP4 quantization, and statistical release gates to [`lyncar98/hybrid-moe-posttraining`](https://github.com/lyncar98/hybrid-moe-posttraining) (leaving thin pointer stubs at the `v0.3` paths so published links never 404).

---

## Repository layout

```text
gateway/        FastAPI proxy: Bearer auth, allow-list routing, 503 warming, content-free metering
k8s/            Gateway, L40S FP8 & Blackwell SM120 NVFP4 model-server manifests, Karpenter + KEDA
model-server/   Optional baked-image Dockerfile profile for pinned FP8 checkpoints
scripts/        No-GPU planning & benchmark CLIs: size_kv_cache.py, benchmark_vllm_serving.py
terraform/      EKS cluster, GPU node pools, IRSA roles, AWS Load Balancer Controller
docs/           Hybrid DeltaNet + GQA KV/prefix-cache sizing and architecture decisions
```

---

## Quickstart (zero GPU needed)

```bash
# 1. Size Blackwell g7.2xlarge (21.81 GiB NVFP4 + FP8 KV -> ~187.8K tokens on 1x 32 GiB GPU):
python scripts/size_kv_cache.py --model qwen3.6-35b-a3b-nvfp4 --concurrency 32 --gpu-memory-utilization 0.90 --sizing-mode qwen-128k

# 2. Check Hybrid GatedDeltaNet 512-token prefix-cache checkpoint alignment:
python scripts/size_kv_cache.py --prefix-tokens 115    # -> 0 cacheable tokens (0.0% hit rate!)
python scripts/size_kv_cache.py --prefix-tokens 2483   # -> 2,048 cacheable tokens (82.5%+ hit rate)

# 3. Inspect measured AWS g7.2xlarge Blackwell serving, cost-per-successful-task & shared-queue fleet baseline:
python scripts/benchmark_vllm_serving.py --reference-report

# 4. Run the gateway & benchmark unit test suites (no GPU or network needed):
cd gateway
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

---

## Why a gateway in front of vLLM at all

vLLM already speaks the OpenAI-compatible API. This gateway owns four things vLLM doesn't:

1. **Caller authentication** (fail-closed Bearer auth).
2. **Warming as a first-class state** (`503` with `Retry-After: 30` and `"type": "service_warming"` when GPU replicas = 0).
3. **Separate process health (`/healthz`) from model readiness (`/readyz`)** so Kubernetes never drops gateway endpoints when the GPU pool scales to zero.
4. **Content-free metering** (one JSON line per request with model, status, latency, and upstream `usage` token counts — never prompt or completion text).

## License

MIT. See [LICENSE](LICENSE).
