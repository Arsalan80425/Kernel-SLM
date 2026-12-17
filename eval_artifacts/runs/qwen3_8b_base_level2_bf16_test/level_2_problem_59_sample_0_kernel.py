import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with Swish activation
@triton.jit
def matmul_swish_kernel(
    A, B, C,  # Input and output matrices
    M, N, K,  # Matrix dimensions
    stride_A, stride_B, stride_C,  # Strides
    scaling_factor,  # Scaling factor
    BLOCK_SIZE: tl.constexpr,
):
    # Compute the position in the matrix C
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    # Compute the block index in the matrix C
    block_idx = pid // num_block
    # Compute the block index in the matrix A
    block_idx_A = pid % num_block
    # Compute the block index in the matrix B
    block_idx_B = pid % num_block
    # Compute the block index in the matrix C
    block_idx_C = pid % num_block

    # Compute the block offset in the matrix A
    offset_A = block_idx_A * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Compute the block offset in the matrix B
    offset_B = block_idx_B * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    # Compute the block offset in the matrix C
    offset_C = block_idx_C * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Load A and B
    A = tl.load(A + offset_A, mask=offset_A < K, other=0.0)
    B = tl.load(B + offset_B, mask=offset_B < N, other=0.0)

    # Compute the matrix multiplication
    C = tl.dot(A, B)

    # Apply Swish activation
    C = C * tl.sigmoid(C)

    # Apply scaling factor
    C = C * scaling_factor

    # Store the result
    tl.store(C + offset_C, C, mask=offset_C < N)

# Triton kernel launcher
def matmul_swish_launcher(A, B, C, M, N, K, scaling_factor, BLOCK_SIZE=128):
    grid = (triton.cdiv(M, BLOCK_SIZE),)
    matmul_swish_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), B.stride(0), C.stride(0),
        scaling_factor,
        BLOCK_SIZE=BLOCK_SIZE
    )

# Custom CUDA C++ kernel for matrix multiplication with Swish activation
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_swish_kernel(
    const half* A, const half* B, half* C,
    int M, int N, int K,
    int stride_A, int stride_B, int stride_C,
    float scaling_factor
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = __half2float(A[row * stride_A + k]);
        float b = __half2float(B[k * stride_B + col]);
        sum += a * b;
    }

    float swish = sum * __float2half(__sigmoidf(sum));
    C[row * stride_C + col] = __float2half(swish * scaling_factor);
}
"""

# Load the CUDA C++ kernel
cuda_kernel = load_inline(
    name="matmul_swish",
    cpp_sources=cpp_sources,
    functions=["matmul_swish_kernel"],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # Allocate output tensor
        output = torch.empty_like(x)
        # Get dimensions
        M = x.size(0)
        N = x.size(1)
        K = self.in_features
        # Launch Triton kernel
        matmul_swish_launcher(
            x, torch.randn(self.out_features, self.in_features).to(torch.bfloat16),
            output, M, N, K, self.scaling_factor
        )
        return output