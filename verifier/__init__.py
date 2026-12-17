"""Subprocess-isolated CUDA/Triton kernel verification, anti-hack auditing, and RLVR scoring."""

from verifier.anti_hack import AntiHackReport, check_candidate_ast
from verifier.prompting import build_kernel_prompt, extract_python_code
from verifier.sandbox import VerificationResult, compute_grpo_reward, verify_candidate_subprocess

__all__ = [
    "AntiHackReport",
    "VerificationResult",
    "build_kernel_prompt",
    "check_candidate_ast",
    "compute_grpo_reward",
    "extract_python_code",
    "verify_candidate_subprocess",
]
