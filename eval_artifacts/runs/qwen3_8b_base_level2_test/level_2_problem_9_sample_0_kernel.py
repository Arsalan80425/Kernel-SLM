import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline
import triton
import triton.language as tl

# Triton kernel for matrix multiplication with custom operations
@triton.jit
def matmul_kernel(
    A, B, C,  # Input and output tensors
    M, N, K,  # Matrix dimensions
    stride_am, stride_ak,  # Strides for A
    stride_bk, stride_bn,  # Strides for B
    stride_cm, stride_cn,  # Strides for C
    subtract_value, multiply_value,  # Constants
    BLOCK_SIZE: tl.constexpr
):
    # Define the block size
    pid = tl.program_id(axis=0)
    num_block_m = tl.cdiv(M, BLOCK_SIZE)
    num_block_n = tl.cdiv(N, BLOCK_SIZE)
    num_block_k = tl.cdiv(K, BLOCK_SIZE)

    # Compute the block index
    block_m = pid % num_block_m
    block_n = (pid // num_block_m) % num_block_n
    block_k = (pid // (num_block_m * num_block_n)) % num_block_k

    # Compute the offset for A and B
    offs_am = (block_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)) * stride_ak
    offs_ak = block_k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_bk = block_k * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_bn = block_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Load A and B
    A_block = tl.load(A + offs_am[:, None] + offs_ak[None, :], mask=offs_ak[None, :] < K, other=0.0)
    B_block = tl.load(B + offs_bk[None, :] + offs_bn[:, None], mask=offs_bn[:, None] < N, other=0.0)

    # Compute the matrix multiplication
    C_block = tl.dot(A_block, B_block)

    # Apply subtraction and multiplication
    C_block = C_block - subtract_value
    C_block = C_block * multiply_value

    # Apply ReLU
    C_block = tl.maximum(C_block, 0.0)

    # Store the result
    offs_cm = block_m * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offs_cn = block_n * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(C + offs_cm[:, None] + offs_cn[None, :], C_block)

# Triton kernel launcher
def matmul_launcher(A, B, C, M, N, K, subtract_value, multiply_value):
    # Determine the block size
    BLOCK_SIZE = 128
    num_block_m = triton.cdiv(M, BLOCK_SIZE)
    num_block_n = triton.cdiv(N, BLOCK_SIZE)
    num_block_k = triton.cdiv(K, BLOCK_SIZE)
    grid = (num_block_m * num_block_n * num_block_k, )
    matmul_kernel[grid](
        A, B, C,
        M, N, K,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        subtract_value, multiply_value,
        BLOCK_SIZE
    )

# Custom CUDA C++ kernel for matrix multiplication with custom operations
cpp_sources = """
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>

__global__ void matmul_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_bk, int stride_bn,
    int stride_cm, int stride_cn,
    float subtract_value, float multiply_value,
    int BLOCK_SIZE
) {
    int block_m = blockIdx.x / (BLOCK_SIZE * BLOCK_SIZE);
    int block_n = (blockIdx.x / BLOCK_SIZE) % BLOCK_SIZE;
    int block_k = blockIdx.x % BLOCK_SIZE;

    int row = block_m * BLOCK_SIZE + threadIdx.x;
    int col = block_n * BLOCK_SIZE + threadIdx.y;

    float value = 0.0f;
    for (int k = block_k * BLOCK_SIZE; k < K; k += BLOCK_SIZE) {
        float a = A[row * stride_am + k * stride_ak];
        float b = B[k * stride_bk + col * stride_bn];
        value += a * b;
    }

    value -= subtract_value;
    value *= multiply_value;
    value = max(value, 0.0f);

    C[row * stride_cm + col * stride_cn] = value;
}
"""

# Load the CUDA C++ kernel
class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value

    def forward(self, x):
        # Ensure input is contiguous
        x = x.contiguous()
        # Allocate output tensor
        output = torch.empty_like(x)
        # Launch the kernel
        matmul_launcher(x, x, output, self.out_features, self.out_features, self.in_features, self.subtract_value, self.multiply_value)
        return output

# Load the CUDA C++ kernel
load_inline(
    name="matmul_kernel",
    cpp_sources=cpp_sources,
    functions=["matmul_kernel"],
    verbose=True
)

# Example usage
batch_size = 1024
in_features = 8192
out_features = 8192
subtract_value = 2.0
multiply_value = 1.5

model = ModelNew(in_features, out_features, subtract_value, multiply_value)
x = torch.rand(batch_size, in_features)
output = model(x)