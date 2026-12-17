# Kernel-SLM: Zero-Leakage RLVR GPU Kernel Optimizer (`Qwen/Qwen3-8B`)

An open-weight Small Language Model trained purely via **Verified Self-Distillation + Multi-Turn Self-Repair SFT + Dr. GRPO RLVR** on **isolated out-of-distribution workloads** (23 procedural PyTorch families + CSP Random Operator DAGs + decontaminated external modules) with real `nvcc`/Triton compilation and A100 TF32/BF16 CUDA Event timing feedback.

- **Weights (Hugging Face):** [`Arsalan804/kernel-slm-qwen3-8b`](https://huggingface.co/Arsalan804/kernel-slm-qwen3-8b)
- **Interactive Leaderboard:** [`results/leaderboard.html`](results/leaderboard.html) (open locally or host via GitHub Pages)

![KernelBench-Verified Summary](assets/kernelbench_results.png)

| A100 SM80 Pipeline | Anti-Hack AST & D1–D4 Gate | Generated CUDA C++ & L1 Lift |
|---|---|---|
| ![A100 SM80 Pipeline](assets/a100_architecture.png) | ![Anti-Hack Gate](assets/anti_hack_d1_d4.png) | ![CUDA Kernel and L1 Lift](assets/cuda_kernel_l1_lift.png) |

## Benchmark Results on `KernelBench-Verified` (NVIDIA A100 80GB PCIe)

Evaluated strictly on held-out `eval/kernel_bench_verified` with **4-distribution anti-hack hidden tests (`D1–D4`)**, **TF32 (`torch.set_float32_matmul_precision("high")`)** and **BF16** baselines, and **excluded degenerate tasks `{2: {23, 80, 83}}`**.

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

### 5-Turn Execution-Guided Iterative Refinement (`Turn@5`)

| Run | Problems | Hidden-Verified Solved | Fast_1.0 (`>= 1.0x`) |
|---|---|---|---|
| `level1 (Turn 3)` | 100 | 10 (10.0%) | 3 (3.0%) |
| `level2 (Turn 3)` | 100 | 9 (9.0%) | 7 (7.0%) |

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

## Zero Data Leakage & Anti-Contamination Audit

- Blacklist indexed **`271`** held-out KernelBench reference modules.
- **AST Isomorphic Clones Remaining in Training:** `0` (threshold: strict `0`).
- **Max Code 8-Gram Overlap Allowed:** `< 0.3`.
- **RL Training Isolation:** Enforced by `tests/test_anti_leakage.py` (`synth/`, `verifier/`, and `train/` contain zero references or imports to `eval/` or `eval_harness/`).

## Training & Verifier Architecture

- **Synthetic Curriculum (`synth/`):** 23 PyTorch operator families + DRTriton-style CSP random DAG composer across FP32 (TF32) & BF16, paired with perturbed non-power-of-two dynamic shape verification.
- **Anti-Hack Sandbox (`verifier/`):** Subprocess-isolated `nvcc` / Triton compiler blocking fallback PyTorch ops (`F.*`, `torch.matmul`, helper delegation, `torch._inductor`), requiring `D1–D4` sign-negated/shifted numerical equivalence (`rtol=1e-3` FP32 TF32, `rtol=1e-2` BF16).
- **RLVR Optimization (`train/`):** Stage 1 verified hybrid + multi-turn repair SFT (`LoRA r=64`), followed by Stage 2 Dr. GRPO (`loss_type="dr_grpo"`, anti-lazy speedup shaping). Logged RL batch stats (`113` batches): mean `compile_rate=44.5%`, mean `correct_rate=4.0%`, mean `fast_1_0_rate=2.7%`, peak batch `mean_speedup_correct=4.14x`.
