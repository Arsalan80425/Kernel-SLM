import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with ReLU and division
@triton.jit
def matmul_relu_div_kernel(
    in_ptr, out_ptr, weight_ptr, bias_ptr, divisor,
    in_rows, in_cols, out_rows, out_cols,
    BLOCK_SIZE: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    GROUP_SIZE_N: tl.constexpr,
    GROUP_SIZE_K: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
    num_cta_m: tl.constexpr,
    num_cta_n: tl.constexpr,
    num_cta_k: tl.constexpr,
):
    # Compute the local thread indices
    pid = tl.program_id(axis=0)
    pid_m = pid // (num_cta_n * num_cta_k)
    pid_n = (pid // num_cta_k) % num_cta_n
    pid_k = pid % num_cta_k

    # Compute the local thread position within the block
    m = pid_m * GROUP_SIZE_M + tl.arange(0, GROUP_SIZE_M)
    n = pid_n * GROUP_SIZE_N + tl.arange(0, GROUP_SIZE_N)
    k = pid_k * GROUP_SIZE_K + tl.arange(0, GROUP_SIZE_K)

    # Load input and weight
    a = tl.load(in_ptr + m[:, None] * in_cols + k[None, :], mask=k[None, :] < in_cols, other=0.0)
    b = tl.load(weight_ptr + k[None, :] * out_cols + n[:, None], mask=k[None, :] < out_cols, other=0.0)

    # Compute matrix multiplication
    c = tl.dot(a, b)

    # Add bias
    if bias_ptr is not None:
        bias = tl.load(bias_ptr + n[:, None], mask=n[:, None] < out_cols, other=0.0)
        c += bias

    # Apply ReLU
    c = tl.maximum(c, 0.0)

    # Apply division
    c /= divisor

    # Store output
    tl.store(out_ptr + m[:, None] * out_cols + n[:, None], c, mask=m[:, None] < out_rows and n[:, None] < out_cols)

# Triton kernel launcher
def matmul_relu_div_launcher(in_tensor, out_tensor, weight_tensor, bias_tensor, divisor):
    in_rows, in_cols = in_tensor.shape
    out_rows, out_cols = out_tensor.shape
    num_warps = 4
    num_stages = 2
    num_cta_m = (in_rows + 128 - 1) // 128
    num_cta_n = (out_cols + 128 - 1) // 128
    num_cta_k = (in_cols + 128 - 1) // 128
    grid = (num_cta_m * num_cta_n * num_cta_k, )
    matmul_relu_div_kernel[grid](
        in_tensor, out_tensor, weight_tensor, bias_tensor, divisor,
        in_rows, in_cols, out_rows, out_cols,
        BLOCK_SIZE=128,
        GROUP_SIZE_M=128,
        GROUP_SIZE_N=128,
        GROUP_SIZE_K=128,
        num_warps=num_warps,
        num_stages=num_stages,
        num_cta_m=num_cta_m,
        num_cta_n=num_cta_n,
        num_cta_k=num_cta_k
    )

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.divisor = divisor
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16))
        self.bias = nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
    
    def forward(self, x):
        # Ensure input is bfloat16
        x = x.to(torch.bfloat16)
        # Initialize output
        out = torch.empty_like(x)
        # Launch Triton kernel
        matmul_relu_div_launcher(x, out, self.weight, self.bias, self.divisor)
        return out