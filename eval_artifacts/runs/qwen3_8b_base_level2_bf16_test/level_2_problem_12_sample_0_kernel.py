import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for GEMM with BF16 inputs and FP32 accumulators
@triton.jit
def gemm_kernel(
    A, B, C,  # Input matrices
    M, N, K,  # Dimensions
    stride_A, stride_B, stride_C,  # Strides
    alpha, beta,  # Scaling factors
    BLOCK_SIZE: tl.constexpr
):
    # Compute the position in the matrix
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0
    block_k = 0

    # Initialize accumulator
    acc = tl.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=tl.float32)

    # Iterate over blocks
    for block_k in range(0, K, BLOCK_SIZE):
        # Load A and B blocks
        a = tl.load(A + block_m + tl.arange(0, BLOCK_SIZE) * stride_A + block_k, mask=tl.arange(0, BLOCK_SIZE) < K - block_k, other=0.0)
        b = tl.load(B + block_k + tl.arange(0, BLOCK_SIZE) * stride_B + block_n, mask=tl.arange(0, BLOCK_SIZE) < K - block_k, other=0.0)

        # Compute the dot product
        acc += tl.dot(a, b)

    # Store the result
    tl.store(C + block_m + tl.arange(0, BLOCK_SIZE) * stride_C + block_n, acc, mask=tl.arange(0, BLOCK_SIZE) < M - block_m)

# Triton kernel for LeakyReLU
@triton.jit
def leaky_relu_kernel(
    x, y,  # Input and output
    M, N,  # Dimensions
    negative_slope,  # Slope parameter
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    num_block = tl.num_programs(axis=0)
    block_m = pid * BLOCK_SIZE
    block_n = 0

    # Iterate over blocks
    for block_n in range(0, N, BLOCK_SIZE):
        # Load input
        x_block = tl.load(x + block_m + tl.arange(0, BLOCK_SIZE) * stride_x + block_n, mask=tl.arange(0, BLOCK_SIZE) < N - block_n, other=0.0)

        # Apply LeakyReLU
        y_block = tl.where(x_block >= 0, x_block, x_block * negative_slope)

        # Store result
        tl.store(y + block_m + tl.arange(0, BLOCK_SIZE) * stride_y + block_n, y_block, mask=tl.arange(0, BLOCK_SIZE) < M - block_m)

# Custom CUDA C++ kernel for GEMM and LeakyReLU
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(
    const half* A, const half* B, half* C,
    int M, int N, int K,
    int stride_A, int stride_B, int stride_C,
    float alpha, float beta
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = __half2float(A[row * stride_A + k]);
        float b = __half2float(B[k * stride_B + col]);
        acc += a * b;
    }

    C[row * stride_C + col] = __float2half(alpha * acc + beta * __half2float(C[row * stride_C + col]));
}

__global__ void leaky_relu_kernel(
    const half* x, half* y,
    int M, int N,
    float negative_slope
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    float val = __half2float(x[row * N + col]);
    y[row * N + col] = __float2half(val >= 0 ? val : val * negative_slope);
}
"""

# Load the CUDA C++ kernel
gemm_kernel_cuda = load_inline(
    name="gemm_kernel",
    cpp_sources=cpp_sources,
    cuda_sources="",
    functions=["gemm_kernel", "leaky_relu_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.multiplier = multiplier
        self.negative_slope = negative_slope

    def forward(self, x):
        # Ensure input is BF16
        x = x.to(torch.bfloat16)
        batch_size = x.shape[0]
        in_channels = x.shape[1]
        out_channels = self.out_features

        # Allocate output
        output = torch.empty((batch_size, out_channels), dtype=torch.bfloat16, device=x.device)

        # Launch GEMM kernel
        gemm_kernel_cuda(
            A=x.data_ptr(),
            B=torch.randn(out_channels, in_channels, dtype=torch.bfloat16, device=x.device).data_ptr(),
            C=output.data_ptr(),
            M=batch_size,
            N=out_channels,
            K=in_channels,
            stride_A=in_channels,
            stride_B=out_channels,
            stride_C=out_channels,
            alpha=self.multiplier,
            beta=1.0,
            grid=(triton.cdiv(batch_size, 128), triton.cdiv(out_channels, 128), 1)
        )

        # Launch LeakyReLU kernel
        leaky_relu_kernel_cuda(
            x=output.data_ptr(),
            y=output.data_ptr(),
            M=batch_size,
            N=out_channels,
            negative_slope=self.negative_slope,
            grid=(triton.cdiv(batch_size, 128), triton.cdiv(out_channels, 128), 1)
        )

        return output