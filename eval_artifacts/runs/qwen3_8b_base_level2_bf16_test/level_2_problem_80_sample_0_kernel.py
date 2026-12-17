import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM with BF16 inputs and FP32 accumulators
@triton.jit
def gemm_kernel(
    A, B, C,  # Input matrices
    M, N, K,  # Dimensions
    stride_A, stride_B, stride_C,  # Strides
    num_warps=4,  # Number of warps
    BLOCK_SIZE: tl.constexpr = 64,
):
    # Compute the block indices
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid // num_block
    block_n = pid % num_block

    # Compute the block offsets
    offs_m = block_m * BLOCK_SIZE
    offs_n = block_n * BLOCK_SIZE
    offs_k = tl.arange(0, BLOCK_SIZE)

    # Load A and B
    a = tl.load(A + offs_m + offs_k * stride_A, mask=offs_k < K, other=0.0)
    b = tl.load(B + offs_k + offs_n * stride_B, mask=offs_k < K, other=0.0)

    # Compute C
    c = tl.dot(a, b)
    tl.store(C + offs_m + offs_n * stride_C, c)

# Triton kernel for max operation
@triton.jit
def max_kernel(
    x, y,  # Input and output
    M, N,  # Dimensions
    stride_x, stride_y,  # Strides
    num_warps=4,
    BLOCK_SIZE: tl.constexpr = 64,
):
    # Compute the block indices
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid // num_block
    block_n = pid % num_block

    # Compute the block offsets
    offs_m = block_m * BLOCK_SIZE
    offs_n = block_n * BLOCK_SIZE
    offs_k = tl.arange(0, BLOCK_SIZE)

    # Load x
    x_val = tl.load(x + offs_m + offs_n * stride_x, mask=offs_k < N, other=-float('inf'))

    # Compute max
    y_val = tl.max(x_val)
    tl.store(y + offs_m + offs_n * stride_y, y_val)

# Triton kernel for mean operation
@triton.jit
def mean_kernel(
    x, y,  # Input and output
    M, N,  # Dimensions
    stride_x, stride_y,  # Strides
    num_warps=4,
    BLOCK_SIZE: tl.constexpr = 64,
):
    # Compute the block indices
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid // num_block
    block_n = pid % num_block

    # Compute the block offsets
    offs_m = block_m * BLOCK_SIZE
    offs_n = block_n * BLOCK_SIZE
    offs_k = tl.arange(0, BLOCK_SIZE)

    # Load x
    x_val = tl.load(x + offs_m + offs_n * stride_x, mask=offs_k < N, other=0.0)

    # Compute mean
    y_val = tl.sum(x_val) / N
    tl.store(y + offs_m + offs_n * stride_y, y_val)

# Triton kernel for GELU activation
@triton.jit
def gelu_kernel(
    x, y,  # Input and output
    M, N,  # Dimensions
    stride_x, stride_y,  # Strides
    num_warps=4,
    BLOCK_SIZE: tl.constexpr = 64,
):
    # Compute the block indices
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid // num_block
    block_n = pid % num_block

    # Compute the block offsets
    offs_m = block_m * BLOCK_SIZE
    offs_n = block_n * BLOCK_SIZE
    offs_k = tl.arange(0, BLOCK_SIZE)

    # Load x
    x_val = tl.load(x + offs_m + offs_n * stride_x, mask=offs_k < N, other=0.0)

    # Compute GELU
    y_val = 0.5 * x_val * (1.0 + tl.erf(x_val / tl.sqrt(2.0)))
    tl.store(y + offs_m + offs_n * stride_y, y_val)

# Custom CUDA C++ kernel for GEMM with BF16 inputs and FP32 accumulators
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(
    const half* A, const half* B, float* C,
    int M, int N, int K,
    int stride_A, int stride_B, int stride_C
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = __half2float(A[row * stride_A + k]);
        float b = __half2float(B[k * stride_B + col]);
        sum += a * b;
    }
    C[row * stride_C + col] = sum;
}
"""

# Custom CUDA C++ kernel for max operation
cpp_sources += """
__global__ void max_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_x, int stride_y
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float max_val = -INFINITY;
    for (int k = 0; k < N; ++k) {
        float val = __half2float(x[row * stride_x + k]);
        if (val > max_val) {
            max_val = val;
        }
    }
    y[row * stride_y + col] = __float2half(max_val);
}
"""

# Custom CUDA C++ kernel for mean operation
cpp_sources += """
__global__ void mean_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_x, int stride_y
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += __half2float(x[row * stride_x + k]);
    }
    float mean_val = sum / N;
    y[row * stride_y + col] = __float2half(mean_val);
}
"""

# Custom CUDA C++ kernel for GELU activation
cpp_sources += """
__global__ void gelu_kernel(
    const half* x, half* y,
    int M, int N,
    int stride_x, int stride_y
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float val = __half2float(x[row * stride_x + col]);
    float gelu_val = 0.5f * val * (1.0f + erf(val / sqrt(2.0f)));
    y[row * stride_y + col] = __float2half(gelu_val);
}
"""

# Load the CUDA C++ kernels
load_inline(
    name="custom_kernels",
    cpp_sources=cpp_sources,
    functions=[
        "gemm_kernel",
        "max_kernel",
        "mean_kernel",
        "gelu_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.max_dim = max_dim

    def forward(self, x):
        # GEMM
        A = x
        B = torch.randn(self.in_features, self.out_features, dtype=torch.bfloat16, device=x.device)
        C = torch.zeros(x.shape[0], self.out_features, dtype=torch.float32, device=x.device)
        grid = (triton.cdiv(self.out_features, 64), triton.cdiv(x.shape[0], 64))
        gemm_kernel[grid](A, B, C, x.shape[0], self.out_features, self.in_features, A.stride(0), B.stride(0), C.stride(0))

        # Max operation
        D = torch.zeros(x.shape[0], self.out_features, dtype=torch.bfloat16, device=x.device)
        grid = (triton.cdiv(self.out_features, 64), triton.cdiv(x.shape[0], 64))
        max_kernel[grid](C, D, x.shape[0], self.out_features, C.stride(0), D.stride(0))

        # Mean operation
        E = torch.zeros(x.shape[0], self.out_features, dtype=torch.bfloat16, device=x.device)
        grid = (triton.cdiv(self.out_features, 64), triton.cdiv(x.shape[0], 64))
        mean_kernel[grid](C, E, x.shape[0], self.out_features, C.stride(0), E.stride(0))

        # Subtraction
        F = torch.zeros(x.shape[0], self.out_features, dtype=torch.bfloat16, device=x.device)
        grid = (triton.cdiv(self.out_features, 64), triton.cdiv(x.shape[0], 64))
        F = F - E

        # GELU activation
        G = torch.zeros(x.shape[0], self.out_features, dtype=torch.bfloat16, device=x.device)
        grid = (triton.cdiv(self.out_features, 64), triton.cdiv(x.shape[0], 64))
        gelu_kernel[grid](F, G, x.shape[0], self.out_features, F.stride(0), G.stride(0))

        return G