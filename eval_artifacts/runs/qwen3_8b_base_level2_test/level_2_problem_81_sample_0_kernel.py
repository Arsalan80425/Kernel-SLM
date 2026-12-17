import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM with Swish, scaling, clamping, and tanh
@triton.jit
def gemm_swish_tanh_kernel(
    A, B, C,  # Input matrices
    bias,     # Bias vector
    out,      # Output matrix
    M, N, K,  # Dimensions
    strideA, strideB, strideC, strideBias, strideOut,  # Strides
    scale,    # Scale factor
    dtype: tl.dtype,  # Data type
):
    # Define block size
    BLOCK = 128
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the block index
    block_idx = pid // num_block
    # Compute the row and column indices
    row = block_idx // num_block
    col = block_idx % num_block
    # Compute the offset in the matrix
    row_offsets = row * BLOCK
    col_offsets = col * BLOCK
    # Initialize accumulator
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    # Load A and B
    for k in range(0, K, BLOCK):
        a = tl.load(A + row_offsets + k * strideA, mask=tl.arange(0, BLOCK) < K - k, other=0.0)
        b = tl.load(B + col_offsets + k * strideB, mask=tl.arange(0, BLOCK) < K - k, other=0.0)
        acc += tl.dot(a, b)
    # Add bias
    bias_val = tl.load(bias + row_offsets, mask=tl.arange(0, BLOCK) < M, other=0.0)
    acc += bias_val
    # Scale
    acc = acc * scale
    # Apply Swish
    swish = acc * tl.sigmoid(acc)
    # Clamp
    clamped = tl.clamp(swish, -1.0, 1.0)
    # Apply Tanh
    tanh = tl.tanh(clamped)
    # Clamp again
    final = tl.clamp(tanh, -1.0, 1.0)
    # Store result
    tl.store(out + row_offsets + col_offsets, final)

# Custom CUDA C++ kernel for GEMM with Swish, scaling, clamping, and tanh
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_swish_tanh_kernel(
    const float* A, const float* B, const float* bias, float* out,
    int M, int N, int K,
    int strideA, int strideB, int strideBias, int strideOut,
    float scale
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;

    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += A[row * strideA + k] * B[col * strideB + k];
    }
    acc += bias[row * strideBias];
    acc *= scale;

    float swish = acc * sigmoid(acc);
    float clamped = fminf(fmaxf(swish, -1.0f), 1.0f);
    float tanh_val = tanhf(clamped);
    clamped = fminf(fmaxf(tanh_val, -1.0f), 1.0f);

    out[row * strideOut + col] = clamped;
}
"""

# Load the CUDA C++ kernel
gemm_swish_tanh = load_inline(
    name="gemm_swish_tanh",
    cpp_sources=cpp_sources,
    functions=["gemm_swish_tanh_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=torch.float32))
        self.bias_tensor = nn.Parameter(torch.randn(out_features, dtype=torch.float32)) if bias else None
        self.scale = 1.0

    def forward(self, x):
        # Ensure input is FP32
        x = x.to(torch.float32)
        # Compute GEMM
        M = x.size(0)
        N = self.out_features
        K = self.in_features
        strideA = K
        strideB = K
        strideBias = 1
        strideOut = N
        # Launch kernel
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        gemm_swish_tanh_kernel[grid](x, self.weight, self.bias_tensor, x, M, N, K, strideA, strideB, strideBias, strideOut, self.scale)
        return x