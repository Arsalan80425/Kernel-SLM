import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for GEMM (General Matrix Multiply)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
    # Each thread computes one element of the output matrix C.
    # The thread id is used to compute which element to compute.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (M * N + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the row and column indices
    row = block_idx // N
    col = block_idx % N
    # Compute the offset in the matrix
    offset = row * strideC + col
    # Initialize the accumulator
    acc = tl.zeros((block_size,), dtype=tl.float32)
    # Iterate over the columns of A and rows of B
    for k in range(K):
        # Load the row of A
        a = tl.load(A + row * strideA + k, mask=tl.arange(0, block_size) < K, other=0.0)
        # Load the column of B
        b = tl.load(B + k * strideB + col, mask=tl.arange(0, block_size) < K, other=0.0)
        # Compute the dot product
        acc += tl.dot(a, b)
    # Store the result
    tl.store(C + offset, acc)

# Triton kernel for Swish activation
@triton.jit
def swish_kernel(x, y, M, N, strideX, strideY):
    # Each thread computes one element of the output matrix y.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (M * N + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the row and column indices
    row = block_idx // N
    col = block_idx % N
    # Compute the offset in the matrix
    offset = row * strideY + col
    # Load the input
    x_val = tl.load(x + offset, other=0.0)
    # Compute the Swish activation
    y_val = x_val * tl.sigmoid(x_val)
    # Store the result
    tl.store(y + offset, y_val)

# Triton kernel for Tanh activation
@triton.jit
def tanh_kernel(x, y, M, N, strideX, strideY):
    # Each thread computes one element of the output matrix y.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (M * N + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the row and column indices
    row = block_idx // N
    col = block_idx % N
    # Compute the offset in the matrix
    offset = row * strideY + col
    # Load the input
    x_val = tl.load(x + offset, other=0.0)
    # Compute the Tanh activation
    y_val = tl.tanh(x_val)
    # Store the result
    tl.store(y + offset, y_val)

# Triton kernel for Clamp operation
@triton.jit
def clamp_kernel(x, y, M, N, min_val, max_val, strideX, strideY):
    # Each thread computes one element of the output matrix y.
    pid = tl.program_id(axis=0)
    # Compute the block size
    block_size = 128
    # Compute the number of blocks
    num_blocks = (M * N + block_size - 1) // block_size
    # Compute the block index
    block_idx = pid // num_blocks
    # Compute the row and column indices
    row = block_idx // N
    col = block_idx % N
    # Compute the offset in the matrix
    offset = row * strideY + col
    # Load the input
    x_val = tl.load(x + offset, other=0.0)
    # Compute the Clamp operation
    y_val = tl.maximum(tl.minimum(x_val, max_val), min_val)
    # Store the result
    tl.store(y + offset, y_val)

# Custom CUDA C++ kernel for GEMM (General Matrix Multiply)
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        float a = A[row * strideA + k];
        float b = B[k * strideB + col];
        acc += a * b;
    }
    C[row * strideC + col] = acc;
}
"""

# Custom CUDA C++ kernel for Swish activation
cpp_sources_swish = """
__global__ void swish_kernel(float* x, float* y, int M, int N, int strideX, int strideY) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float x_val = x[row * strideX + col];
    float y_val = x_val * __sigmoidf(x_val);
    y[row * strideY + col] = y_val;
}
"""

# Custom CUDA C++ kernel for Tanh activation
cpp_sources_tanh = """
__global__ void tanh_kernel(float* x, float* y, int M, int N, int strideX, int strideY) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float x_val = x[row * strideX + col];
    float y_val = __tanhf(x_val);
    y[row * strideY + col] = y_val;
}
"""

# Custom CUDA C++ kernel for Clamp operation
cpp_sources_clamp = """
__global__ void clamp_kernel(float* x, float* y, int M, int N, float min_val, float max_val, int strideX, int strideY) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float x_val = x[row * strideX + col];
    float y_val = fmaxf(fminf(x_val, max_val), min_val);
    y[row * strideY + col] = y_val;
}
"""

# Load the CUDA C++ kernels
gemm_kernel_cuda = load_inline(
    name="gemm_kernel",
    cpp_sources=cpp_sources,
    functions=["gemm_kernel"],
    verbose=False
)

swish_kernel_cuda = load_inline(
    name="swish_kernel",
    cpp_sources=cpp_sources_swish,
    functions=["swish_kernel"],
    verbose=False
)

tanh_kernel_cuda = load_inline(
    name="tanh_kernel",
    cpp_sources=cpp_sources_tanh,
    functions=["tanh_kernel"],
    verbose=False
)

clamp_kernel_cuda = load_inline(
    name="clamp_kernel",
    cpp_sources=cpp_sources_clamp,
    functions=["clamp_kernel"],
    verbose=False
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        # Initialize weights and bias
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features, dtype=torch.bfloat16))
        if bias:
            self.bias = torch.nn.Parameter(torch.randn(out_features, dtype=torch.bfloat16))
        else:
            self.register_parameter('bias', None)

    def forward(self, x):
        # GEMM: Matrix multiplication
        M = x.shape[0]
        N = self.in_features
        K = self.out_features
        # Allocate output
        output = torch.empty((M, K), dtype=x.dtype, device=x.device)
        # Launch GEMM kernel
        grid = (triton.cdiv(K, 128), triton.cdiv(N, 128))
        gemm_kernel[grid](x, self.weight, output, M, N, K, x.stride(1), self.weight.stride(1), output.stride(1), 1.0, 0.0)
        # Swish activation
        swish_output = torch.empty((M, K), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(K, 128), triton.cdiv(N, 128))
        swish_kernel[grid](output, swish_output, M, N, output.stride(1), swish_output.stride(1))
        # Divide by 2.0
        swish_output = swish_output / 2.0
        # Clamp between -1 and 1
        clamp_output = torch.empty((M, K), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(K, 128), triton.cdiv(N, 128))
        clamp_kernel[grid](swish_output, clamp_output, M, N, -1.0, 1.0, swish_output.stride(1), clamp_output.stride(1))
        # Tanh activation
        tanh_output = torch.empty((M, K), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(K, 128), triton.cdiv(N, 128))
        tanh_kernel[grid](clamp_output, tanh_output, M, N, clamp_output.stride(1), tanh_output.stride(1))
        # Clamp between -1 and 1
        final_output = torch.empty((M, K), dtype=x.dtype, device=x.device)
        grid = (triton.cdiv(K, 128), triton.cdiv(N, 128))
        clamp_kernel[grid](tanh_output, final_output, M, N, -1.0, 1.0, tanh_output.stride(1), final_output.stride(1))
        return final_output