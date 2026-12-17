import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for Gemm (BF16 input, FP32 accumulator, BF16 output)
@triton.jit
def gemm_kernel(
    A, B, C,  # Input matrices
    M, N, K,  # Dimensions
    strideA, strideB, strideC,  # Strides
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
    a = tl.load(A + offs_m + offs_k * strideA, mask=offs_k < K, other=0.0)
    b = tl.load(B + offs_k + offs_n * strideB, mask=offs_k < K, other=0.0)

    # Compute C
    c = tl.dot(a, b)

    # Store C
    tl.store(C + offs_m + offs_n * strideC, c)

# Triton kernel for GlobalAvgPool
@triton.jit
def global_avg_pool_kernel(
    input, output,  # Input and output tensors
    M, N,  # Dimensions
    stride_input, stride_output,  # Strides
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

    # Load input
    input_val = tl.load(input + offs_m + offs_n * stride_input, mask=offs_k < N, other=0.0)

    # Compute average
    sum_val = tl.sum(input_val)
    avg_val = sum_val / N

    # Store output
    tl.store(output + offs_m + offs_n * stride_output, avg_val)

# Triton kernel for LogSumExp
@triton.jit
def logsumexp_kernel(
    input, output,  # Input and output tensors
    M, N,  # Dimensions
    stride_input, stride_output,  # Strides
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

    # Load input
    input_val = tl.load(input + offs_m + offs_n * stride_input, mask=offs_k < N, other=0.0)

    # Compute max and sum
    max_val = tl.max(input_val)
    sum_val = tl.sum(input_val - max_val)

    # Compute logsumexp
    logsumexp_val = max_val + tl.math.log(sum_val)

    # Store output
    tl.store(output + offs_m + offs_n * stride_output, logsumexp_val)

# Triton kernel for GELU
@triton.jit
def gelu_kernel(
    input, output,  # Input and output tensors
    M, N,  # Dimensions
    stride_input, stride_output,  # Strides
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

    # Load input
    input_val = tl.load(input + offs_m + offs_n * stride_input, mask=offs_k < N, other=0.0)

    # Compute GELU
    x = input_val
    cdf = 0.5 * (1.0 + tl.math.erf(x * 1.41421356 / 2.0))
    gelu_val = x * cdf

    # Store output
    tl.store(output + offs_m + offs_n * stride_output, gelu_val)

# Triton kernel for ResidualAdd
@triton.jit
def residual_add_kernel(
    A, B, C,  # Input tensors
    M, N,  # Dimensions
    strideA, strideB, strideC,  # Strides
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

    # Load A and B
    a = tl.load(A + offs_m + offs_n * strideA, mask=offs_k < N, other=0.0)
    b = tl.load(B + offs_m + offs_n * strideB, mask=offs_k < N, other=0.0)

    # Compute C = A + B
    c = a + b

    # Store C
    tl.store(C + offs_m + offs_n * strideC, c)

# Custom CUDA C++ kernel for Gemm (BF16 input, FP32 accumulator, BF16 output)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(
    const half* A, const half* B, half* C,
    int M, int N, int K,
    int strideA, int strideB, int strideC
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = __half2float(A[row * strideA + k]);
        float b = __half2float(B[k * strideB + col]);
        sum += a * b;
    }
    C[row * strideC + col] = __float2half(sum);
}
"""

# Load the CUDA C++ kernel
gemm_kernel_cuda = load_inline(
    name="gemm_kernel",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for GlobalAvgPool
cpp_sources_global_avg_pool = """
#include <cuda_runtime.h>

__global__ void global_avg_pool_kernel(
    const half* input, half* output,
    int M, int N,
    int stride_input, int stride_output
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        sum += __half2float(input[row * stride_input + k]);
    }
    output[row * stride_output + col] = __float2half(sum / N);
}
"""

# Load the CUDA C++ kernel
global_avg_pool_kernel_cuda = load_inline(
    name="global_avg_pool_kernel",
    cpp_sources=cpp_sources_global_avg_pool,
    functions=["global_avg_pool_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for LogSumExp
cpp_sources_logsumexp = """
#include <cuda_runtime.h>

__global__ void logsumexp_kernel(
    const half* input, half* output,
    int M, int N,
    int stride_input, int stride_output
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float max_val = -1e30f;
    float sum = 0.0f;
    for (int k = 0; k < N; ++k) {
        float val = __half2float(input[row * stride_input + k]);
        if (val > max_val) {
            max_val = val;
        }
        sum += expf(val - max_val);
    }
    output[row * stride_output + col] = __float2half(max_val + logf(sum));
}
"""

# Load the CUDA C++ kernel
logsumexp_kernel_cuda = load_inline(
    name="logsumexp_kernel",
    cpp_sources=cpp_sources_logsumexp,
    functions=["logsumexp_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for GELU
cpp_sources_gelu = """
#include <cuda_runtime.h>
#include <math.h>

__global__ void gelu_kernel(
    const half* input, half* output,
    int M, int N,
    int stride_input, int stride_output
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float x = __half2float(input[row * stride_input + col]);
    float cdf = 0.5f * (1.0f + erf(x * 1.41421356f / 2.0f));
    output[row * stride_output + col] = __float2half(x * cdf);
}
"""

# Load the CUDA C++ kernel
gelu_kernel_cuda = load_inline(
    name="gelu_kernel",
    cpp_sources=cpp_sources_gelu,
    functions=["gelu_kernel"],
    verbose=False
)

# Custom CUDA C++ kernel for ResidualAdd
cpp_sources_residual_add = """
#include <cuda_runtime.h>

__global__ void residual_add_kernel(
    const half* A, const half* B, half* C,
    int M, int N,
    int strideA, int strideB, int strideC
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    C[row * strideC + col] = __half2float(A[row * strideA + col]) + __half2float(B[row * strideB + col]);
    C[row * strideC + col] = __float2half(C[row * strideC + col]);
}
"""

# Load the CUDA C++ kernel
residual_add_kernel_cuda = load_inline(
    name="residual_add_kernel",
    cpp_sources=cpp_sources_residual_add,
    functions=["residual_add_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.subtract = torch.nn.Parameter(torch.randn(out_features).bfloat16())

    def forward(self, x):
        # Gemm
        M, N = x.shape
        K = self.in_features
        C = torch.empty(M, self.out_features, dtype=x.dtype, device=x.device)
        gemm_kernel_cuda(
            grid=(triton.cdiv(N, 64), triton.cdiv(M, 64), 1),
            block=(64, 64, 1),
            A=x.data_ptr(), B=self.weight.data_ptr(), C=C.data_ptr(),
            M=M, N=N, K=K,
            strideA=x.stride(0), strideB=self.weight.stride(0), strideC=C.stride(0)
        )

        # Subtract
        x = x - self.subtract

        # GlobalAvgPool
        M, N = x.shape
        C = torch.empty(M, 1, dtype=x.dtype, device=x.device)
        global_avg_pool_kernel_cuda(
            grid=(triton.cdiv(N, 64), triton.cdiv(M, 64), 1),
            block=(64, 64, 1),
            input=x.data_ptr(), output=C.data_ptr(),
            M=M, N=N,
            stride_input=x.stride(0), stride_output=C.stride(0)
        )

        # LogSumExp
        M, N = x.shape
        C = torch.empty(M, 1, dtype=x.dtype, device=x.device)
        logsumexp_kernel_cuda(
            grid=(triton.cdiv(N, 64), triton.cdiv(M, 64), 1),
            block=(64, 64, 1),
            input=x.data_ptr(), output=C.data_ptr(),
            M=M, N=N,
            stride_input=x.stride(0), stride_output=C.stride(0)
        )

        # GELU
        M, N = x.shape
        C = torch.empty(M, N, dtype=x.dtype, device=x.device)
        gelu_kernel_cuda(
            grid=(triton.cdiv(N, 64), triton.cdiv(M, 64), 1),
            block=(64, 64, 1),
            input=x.data_ptr(), output=C.data_ptr(),
            M=M, N=N,
            stride_input=x.stride(0), stride_output=C.stride(0)
        )

        # ResidualAdd
        M, N = x.shape
        C = torch.empty(M, N, dtype=x.dtype, device=x.device)
        residual_add_kernel_cuda(
            grid=(triton.cdiv(N, 64), triton.cdiv(M, 64), 1),
            block=(64, 64, 1),
            A=x.data_ptr(), B=original_x.data_ptr(), C=C.data_ptr(),
            M=M, N=N,
            strideA=x.stride(0), strideB=original_x.stride(0), strideC=C.stride(0)
        )

        return C