"""
Held-out evaluation harness (strictly separate from synth/, verifier/, train/).
Measures exact NVIDIA A100 80GB PyTorch eager baselines (TF32 FP32 + BF16) using
KernelBench-Verified timing & memory helpers.
"""
