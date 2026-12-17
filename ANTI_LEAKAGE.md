# Zero-Leakage & Anti-Contamination Contract

This repository trains a domain-specific Small Language Model (SLM) for **CUDA / Triton GPU kernel optimization** via Supervised Fine-Tuning (SFT) + Reinforcement Learning with Verifiable Rewards (**GRPO**), and evaluates it on **`KernelBench-Verified`** (`eval/kernel_bench_verified/`).

## Hard Rules

1. **Strict Read/Write Isolation of `eval/kernel_bench_verified/`**
   - `eval/kernel_bench_verified/` is **held-out evaluation only**.
   - Zero training scripts (`synth/`, `train/`, `verifier/`) may import, read, list, hash, sample, or condition on any benchmark task files, reference architectures, prompts, or hidden test cases from `eval/kernel_bench_verified/`.
2. **Independent Out-of-Distribution Synthetic Task Generator (`synth/`)**
   - All SFT and GRPO prompts are generated from an **independent procedural PyTorch computation-graph generator** (randomized operator DAGs, algebraic reductions, custom stencil/scan/attention/activation fusions, varied tensor ranks 1D–4D, and randomized shapes).
   - No prompt templates, variable names, class docstrings, or task ordering may be copied from `KernelBench`.
3. **N-Gram & AST Overlap Verification Gate (`tests/test_anti_leakage.py`)**
   - Before any training run starts, automated tests enforce:
     - Zero imports or file path references to `eval/` inside `synth/`, `verifier/`, and `train/`.
     - Clean separation of output artifacts (`/workspace/data/synth` vs `/workspace/eval_runs`).
     - AST / 8-gram similarity checks verifying synthetic tasks are distinct from held-out evaluation tasks during final audit (executed strictly in the isolated audit harness, never leaking eval ASTs back into `synth/`).
4. **Reward-Hacking Prevention in `verifier/` and `eval/`**
   - Evaluation and RL rewards enforce **multi-distribution stress testing (`D1 x1.0`, `D2 x3.0`, `D3 x0.01`, `D4 x(-1.0)`)**, randomized non-power-of-two shapes, AST checks rejecting fallback delegation (`torch.nn.functional.*`, `torch.matmul`, `torch.conv*`, etc. inside optimized forward paths unless verified custom extension calls), TF32 Tensor Core eager baselines (`torch.set_float32_matmul_precision("high")`), and CUDA event synchronization.
