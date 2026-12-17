---
license: apache-2.0
base_model: Qwen/Qwen3-8B
tags:
- cuda
- triton
- gpu-kernels
- rlvr
- grpo
- kernelbench-verified
library_name: transformers
---

# Kernel-SLM (`Qwen/Qwen3-8B` RLVR)

Open-weight A100 (SM80) GPU kernel engineer SLM trained with **Dr. GRPO** using live `nvcc`/Triton execution, 4-distribution `D1–D4` numerical stress verification, and TF32/BF16 CUDA Event speedup rewards.

## Held-Out `KernelBench-Verified` Evaluation (A100 80GB PCIe)

| Run | Split | Problems | Compiled (Pass@1) | Verified Correct (Pass@1) | Fast_1.0 (Pass@1) | Best@N Correct | Best@N Fast_1.0 | GMSR (Correct) | Mem Efficient% |
|---|---|---|---|---|---|---|---|---|---|
| `qwen3_8b_base_level1_bf16_test` | L1 (BF16) | 100 (k=1) | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_base_level1_test` | L1 (FP32) | 100 (k=1) | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_base_level2_bf16_test` | L2 (BF16) | 97 (k=1) | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_base_level2_test` | L2 (FP32) | 97 (k=1) | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_rl_direct_level1_bf16_test` | L1 (BF16) | 100 (k=1) | 78.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_rl_direct_level1_test` | L1 (FP32) | 100 (k=1) | 61.0% ± 0.0% | 19.0% ± 0.0% | 4.0% ± 0.0% | 19.0% | 4.0% | 0.57x | 19.0% |
| `qwen3_8b_rl_direct_level2_bf16_test` | L2 (BF16) | 97 (k=1) | 61.9% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_rl_direct_level2_test` | L2 (FP32) | 97 (k=1) | 50.5% ± 0.0% | 2.1% ± 0.0% | 2.1% ± 0.0% | 2.1% | 2.1% | 1.26x | 2.1% |
| `qwen3_8b_rl_level1_test` | L1 (FP32) | 100 (k=5) | 52.8% ± 3.9% | 18.8% ± 2.0% | 3.6% ± 0.5% | 29.0% | 6.0% | 0.22x | 18.8% |
| `qwen3_8b_rl_level2_test` | L2 (FP32) | 97 (k=5) | 46.2% ± 3.3% | 5.2% ± 2.8% | 4.1% ± 1.8% | 18.6% | 16.5% | 1.03x | 2.5% |
| `qwen3_8b_sft_level1_bf16_test` | L1 (BF16) | 100 (k=1) | 65.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_sft_level1_test` | L1 (FP32) | 100 (k=1) | 60.0% ± 0.0% | 21.0% ± 0.0% | 4.0% ± 0.0% | 21.0% | 4.0% | 0.51x | 21.0% |
| `qwen3_8b_sft_level2_bf16_test` | L2 (BF16) | 97 (k=1) | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% ± 0.0% | 0.0% | 0.0% | 0.00x | 0.0% |
| `qwen3_8b_sft_level2_test` | L2 (FP32) | 97 (k=1) | 48.5% ± 0.0% | 5.2% ± 0.0% | 4.1% ± 0.0% | 5.2% | 4.1% | 0.93x | 4.1% |

### Single-Query (`batch_size=1`) vLLM Serving Latency

| Serving Config | Mean (s/q) | p50 (s/q) | p95 (s/q) | Throughput (tok/s) | Speedup |
|---|---|---|---|---|---|
| Baseline vLLM (`bf16`, `batch=1`) | 9.9697s | 6.576s | 21.2858s | 86.06 | 1.00x |
| + Speculative Decoding (`suffix`, `k=8`) | 3.7904s | 2.5863s | 9.7615s | 228.63 | **2.63x** |

Exact match vs baseline (`n=20`, `temperature=0.0`, `enable_thinking=False`): `exact_text_match_rate=0.45` | `exact_code_match_rate=0.45`.

#### Recommended Low-Latency Batch Serving Snippet (`vLLM`)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/workspace/checkpoints/final_merged",
    dtype="bfloat16",
    speculative_config={"method": "suffix", "num_speculative_tokens": 8},
)
params = SamplingParams(temperature=0.0, max_tokens=2048)
```

## Anti-Contamination Proof

- Audited against `271` held-out benchmark tasks.
- `ast_isomorphism_remaining = 0`, max 8-gram overlap `< 0.3`.
- See `audit/leakage_audit_report.json` and `tests/test_anti_leakage.py` for reproducible verification.
