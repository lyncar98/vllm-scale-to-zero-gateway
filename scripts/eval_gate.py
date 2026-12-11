"""Moved to https://github.com/lyncar98/hybrid-moe-posttraining (`scripts/eval_gate.py`).

In v0.4.0, post-training mixture auditing, ModelOpt NVFP4 quantization, and
paired statistical release gates were extracted into their own dedicated
repository (`lyncar98/hybrid-moe-posttraining`) so `vllm-scale-to-zero-gateway`
stays focused strictly on self-hosted inference serving and scale-to-zero EKS
infrastructure.
"""

from __future__ import annotations

MOVED_TO = "https://github.com/lyncar98/hybrid-moe-posttraining"

if __name__ == "__main__":
    print(f"eval_gate.py moved in v0.4.0 -> {MOVED_TO}/blob/main/scripts/eval_gate.py")
