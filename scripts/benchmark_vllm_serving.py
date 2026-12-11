"""OpenAI-compatible SSE throughput, TTFT/ITL, unit-economics, and prefix-cache benchmark CLI.

Zero external dependencies (Python 3.11+ standard library only).

Supports:
  1. `--reference-report` (no GPU or server needed): prints our measured single-GPU
     AWS `g7.2xlarge` (1x NVIDIA RTX PRO 4500 Blackwell 32 GiB, $2.52/hr On-Demand)
     concurrency sweep (`c = 1, 8, 32, 64`) and 7-call chained agentic prefix-cache
     results on `ChatLPO/qwen36-chile-sft-v3-nvfp4` (`vLLM 0.34.0`).
  2. Live SSE concurrency benchmarking against any OpenAI-compatible `/v1/chat/completions`
     endpoint (gateway or direct vLLM), computing output tok/s, TTFT p50/p99, E2E p50/p99,
     `cached_tokens` prefix-cache hit rate, and `$/1M` output tokens.

Usage:
    python scripts/benchmark_vllm_serving.py --reference-report
    python scripts/benchmark_vllm_serving.py --base-url http://localhost:8080 --model qwen36-nvfp4 --concurrencies 1,8,32
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import ssl
import sys
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any

G7_2XLARGE_HOURLY_USD = 2.52

REFERENCE_BLACKWELL_G7_2XLARGE = {
    "hardware": "AWS g7.2xlarge (1x NVIDIA RTX PRO 4500 Blackwell, 32 GiB GDDR7, SM120)",
    "hourly_usd_ondemand": G7_2XLARGE_HOURLY_USD,
    "runtime": "vllm/vllm-openai:v0.34.0 (--quantization modelopt_fp4 --moe-backend marlin --kv-cache-dtype fp8 --block-size 128)",
    "model": "ChatLPO/qwen36-chile-sft-v3-nvfp4 (21.81 GiB W4A16_NVFP4 + FP8 attn)",
    "physical_fp8_kv_cache_tokens": 187_785,
    "s3_to_nvme_cold_sync_seconds": 25.0,
    "concurrency_sweep_0pct_cache": [
        {
            "concurrency": 1,
            "avg_input_tokens": 2575,
            "avg_output_tokens": 2500,
            "output_tok_s": 190.5,
            "total_tok_s": 386.7,
            "ttft_p50_s": 0.154,
            "ttft_p99_s": 0.154,
            "itl_p50_ms": 5.19,
            "e2e_p50_s": 13.12,
            "peak_kv_cache_pct": 2.0,
            "usd_per_1m_output_tokens": 3.675,
        },
        {
            "concurrency": 8,
            "avg_input_tokens": 2578,
            "avg_output_tokens": 2500,
            "output_tok_s": 700.6,
            "total_tok_s": 1423.2,
            "ttft_p50_s": 0.835,
            "ttft_p99_s": 1.103,
            "itl_p50_ms": 11.08,
            "e2e_p50_s": 28.54,
            "peak_kv_cache_pct": 16.2,
            "usd_per_1m_output_tokens": 0.999,
        },
        {
            "concurrency": 32,
            "avg_input_tokens": 2579,
            "avg_output_tokens": 2500,
            "output_tok_s": 1300.5,
            "total_tok_s": 2642.0,
            "ttft_p50_s": 2.498,
            "ttft_p99_s": 4.338,
            "itl_p50_ms": 23.59,
            "e2e_p50_s": 61.45,
            "peak_kv_cache_pct": 64.6,
            "usd_per_1m_output_tokens": 0.538,
        },
    ],
    "chained_7call_annual_plan_prefix_cached": {
        "single_course_interactive_wall_s": 14.65,
        "single_course_gpu_cost_usd": 0.0103,
        "batch_avg_wall_s_per_course": 7.22,
        "batch_avg_gpu_cost_usd_per_course": 0.0051,
        "warm_512_aligned_prefix_cache_hit_pct": 87.6,
        "warm_512_aligned_ttft_s": 0.099,
    },
}


@dataclass(frozen=True)
class RequestMetrics:
    ok: bool
    status: int
    ttft_s: float
    latency_s: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    error: str = ""


def percentile(values: list[float], p: float) -> float:
    """Linearly interpolated percentile in [0, 100]."""
    if not values:
        return 0.0
    if not (0.0 <= p <= 100.0):
        raise ValueError(f"Percentile must be in [0, 100], got {p}")
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def compute_usd_per_1m_output_tokens(output_tok_s: float, hourly_usd: float = G7_2XLARGE_HOURLY_USD) -> float:
    """Compute GPU compute cost per 1,000,000 generated tokens at sustained throughput."""
    if output_tok_s <= 0:
        raise ValueError("output_tok_s must be positive")
    if hourly_usd < 0:
        raise ValueError("hourly_usd cannot be negative")
    usd_per_sec = hourly_usd / 3600.0
    return round((usd_per_sec / output_tok_s) * 1_000_000.0, 3)


def stream_chat_completion(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 240.0,
) -> RequestMetrics:
    """Execute one streaming `/v1/chat/completions` request and record TTFT + token usage."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path.rstrip("/") + "/v1/chat/completions"

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    ttft: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    conn: http.client.HTTPConnection | None = None

    try:
        if parsed.scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=timeout_s, context=ssl.create_default_context())
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")[:300]
            return RequestMetrics(False, resp.status, 0.0, time.perf_counter() - t0, 0, 0, 0, err)

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            choices = event.get("choices") or []
            if choices and ttft is None:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    ttft = time.perf_counter() - t0
            usage = event.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens") or cached_tokens)

        elapsed = time.perf_counter() - t0
        return RequestMetrics(True, 200, ttft if ttft is not None else elapsed, elapsed, prompt_tokens, completion_tokens, cached_tokens)
    except (OSError, http.client.HTTPException, json.JSONDecodeError, ValueError) as exc:
        return RequestMetrics(False, 0, 0.0, time.perf_counter() - t0, 0, 0, 0, str(exc))
    finally:
        if conn is not None:
            conn.close()


def run_concurrency_level(
    *,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    hourly_usd: float,
) -> dict[str, Any]:
    """Run `concurrency` simultaneous uncached SSE requests to measure throughput & latency."""
    def _one(idx: int) -> RequestMetrics:
        nonce = uuid.uuid4().hex
        prompt = (
            f"[Benchmark request #{idx} nonce={nonce}] "
            "Write a structured multi-unit annual curriculum plan with weekly milestones, "
            "formative checks, and universal design accommodations."
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
        return stream_chat_completion(base_url, api_key, payload)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(_one, range(concurrency)))
    wall_s = time.perf_counter() - t0

    ok_res = [r for r in results if r.ok]
    out_tokens = sum(r.completion_tokens for r in ok_res)
    in_tokens = sum(r.prompt_tokens for r in ok_res)
    cached = sum(r.cached_tokens for r in ok_res)
    out_tok_s = out_tokens / wall_s if wall_s > 0 else 0.0

    return {
        "concurrency": concurrency,
        "succeeded": len(ok_res),
        "failed": len(results) - len(ok_res),
        "wall_s": round(wall_s, 2),
        "output_tok_s": round(out_tok_s, 1),
        "total_tok_s": round((in_tokens + out_tokens) / wall_s, 1) if wall_s > 0 else 0.0,
        "ttft_p50_s": round(percentile([r.ttft_s for r in ok_res], 50), 3),
        "ttft_p99_s": round(percentile([r.ttft_s for r in ok_res], 99), 3),
        "e2e_p50_s": round(percentile([r.latency_s for r in ok_res], 50), 2),
        "e2e_p99_s": round(percentile([r.latency_s for r in ok_res], 99), 2),
        "prefix_cache_hit_pct": round((cached / in_tokens) * 100.0, 1) if in_tokens > 0 else 0.0,
        "usd_per_1m_output_tokens": compute_usd_per_1m_output_tokens(out_tok_s, hourly_usd) if out_tok_s > 0 else None,
    }


def format_reference_report(ref: dict[str, Any]) -> str:
    lines = [
        "=== Blackwell Single-GPU vLLM Serving Reference (Measured Production Baseline) ===",
        f"Hardware:    {ref['hardware']} (${ref['hourly_usd_ondemand']:.2f}/hr On-Demand)",
        f"Runtime:     {ref['runtime']}",
        f"Checkpoint:  {ref['model']}",
        f"KV capacity: {ref['physical_fp8_kv_cache_tokens']:,} physical FP8 KV tokens  |  S3->NVMe cold sync: {ref['s3_to_nvme_cold_sync_seconds']:.1f}s",
        "",
        "1. Uncached concurrency sweep (~2,578 in / 2,500 out tokens, enable_thinking=false)",
    ]
    for row in ref["concurrency_sweep_0pct_cache"]:
        lines.append(
            f"   c={row['concurrency']:<2d}  out={row['output_tok_s']:>7.1f} tok/s  "
            f"total={row['total_tok_s']:>7.1f} tok/s  "
            f"TTFT p50={row['ttft_p50_s']:.3f}s  ITL p50={row['itl_p50_ms']:>5.2f}ms  "
            f"KV={row['peak_kv_cache_pct']:>4.1f}%  "
            f"cost=${row['usd_per_1m_output_tokens']:.3f}/1M out tok"
        )
    ch = ref["chained_7call_annual_plan_prefix_cached"]
    lines.extend([
        "",
        "2. Chained 7-call annual curriculum workflow (512-token GatedDeltaNet prefix-aligned)",
        f"   Interactive (1 course): {ch['single_course_interactive_wall_s']:.2f}s  (${ch['single_course_gpu_cost_usd']:.4f})",
        f"   Batch (4 courses, 28x): {ch['batch_avg_wall_s_per_course']:.2f}s/course  (${ch['batch_avg_gpu_cost_usd_per_course']:.4f}/course)",
        f"   Warm aligned call:      {ch['warm_512_aligned_prefix_cache_hit_pct']:.1f}% prefix cache hit  |  TTFT={ch['warm_512_aligned_ttft_s'] * 1000:.0f}ms",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark vLLM serving throughput, TTFT, and $/1M tokens.")
    parser.add_argument("--reference-report", action="store_true", help="Print the measured AWS g7.2xlarge Blackwell NVFP4 baseline (no server needed).")
    parser.add_argument("--base-url", default="http://localhost:8080", help="Gateway or vLLM base URL.")
    parser.add_argument("--api-key", default="", help="Optional Bearer API key.")
    parser.add_argument("--model", default="qwen36-nvfp4", help="Served model name.")
    parser.add_argument("--concurrencies", default="1,8,32", help="Comma-separated concurrency levels.")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per request.")
    parser.add_argument("--hourly-usd", type=float, default=G7_2XLARGE_HOURLY_USD, help="Instance hourly cost in USD.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args(argv)

    if args.reference_report or not argv:
        if args.json:
            print(json.dumps(REFERENCE_BLACKWELL_G7_2XLARGE, indent=2, sort_keys=True))
        else:
            print(format_reference_report(REFERENCE_BLACKWELL_G7_2XLARGE))
        return 0

    levels = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    sweep = [
        run_concurrency_level(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            concurrency=c,
            max_tokens=args.max_tokens,
            hourly_usd=args.hourly_usd,
        )
        for c in levels
    ]
    if args.json:
        print(json.dumps({"sweep": sweep}, indent=2))
    else:
        for row in sweep:
            print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
