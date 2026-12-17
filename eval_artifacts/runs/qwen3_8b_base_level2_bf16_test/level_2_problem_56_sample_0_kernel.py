import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication with BF16 inputs and FP32 accumulators
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    m = pid * BLOCK_SIZE
    n = 0
    # Compute the block's row and column indices
    for i in range(0, K, BLOCK_SIZE):
        a = tl.load(a_ptr + m + i * stride_ak, mask=tl.arange(0, BLOCK_SIZE) < K - i, other=0.0)
        b = tl.load(b_ptr + i * stride_bk, mask=tl.arange(0, BLOCK_SIZE) < K - i, other=0.0)
        c = tl.dot(a, b)
        tl.store(c_ptr + m + n * stride_cn, c)
        n += 1

# Triton kernel for sigmoid function
@triton.jit
def sigmoid_kernel(
    x_ptr, y_ptr,
    N,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block's row and column indices
    for i in range(0, N, BLOCK_SIZE):
        x = tl.load(x_ptr + i + n, mask=tl.arange(0, BLOCK_SIZE) < N - i, other=0.0)
        y = 1.0 / (1.0 + tl.exp(-x))
        tl.store(y_ptr + i + n, y)

# Triton kernel for sum along a dimension
@triton.jit
def sum_kernel(
    x_ptr, y_ptr,
    N,
    BLOCK_SIZE: tl.constexpr
):
    # Compute the block index
    pid = tl.program_id(axis=0)
    # Compute the block position in the matrix
    n = pid * BLOCK_SIZE
    # Compute the block's row and column indices
    for i in range(0, N, BLOCK_SIZE):
        x = tl.load(x_ptr + i + n, mask=tl.arange(0, BLOCK_SIZE) < N - i, other=0.0)
        y = tl.sum(x)
        tl.store(y_ptr + n, y)

# Custom CUDA C++ extension for matrix multiplication
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void matmul_kernel(
    const half* a, const half* b, half* c,
    int M, int N, int K,
    int stride_am, int stride_ak,
    int stride_bk, int stride_bn,
    int stride_cm, int stride_cn
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __half2float(a[m * stride_am + k * stride_ak]) * __half2float(b[k * stride_bk + n * stride_bn]);
    }
    c[m * stride_cm + n * stride_cn] = __float2half(acc);
}

__global__ void sigmoid_kernel(
    const half* x, half* y,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x_val = __half2float(x[i]);
    float y_val = 1.0f / (1.0f + __expf(-x_val));
    y[i] = __float2half(y_val);
}

__global__ void sum_kernel(
    const half* x, half* y,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float sum = 0.0f;
    for (int j = 0; j < N; ++j) {
        sum += __half2float(x[j]);
    }
    y[i] = __float2half(sum);
}
"""

# Load the CUDA C++ extension
model_new_cuda = load_inline(
    name="model_new_cuda",
    cpp_sources=cpp_sources,
    functions=[
        "matmul_kernel",
        "sigmoid_kernel",
        "sum_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size

    def forward(self, x):
        # Ensure input is BF16
        x = x.to(torch.bfloat16)
        # Matrix multiplication
        # Launch matmul kernel
        M = x.shape[0]
        N = self.hidden_size
        K = self.input_size
        # Grid and block sizes
        grid = (triton.cdiv(M, 128), triton.cdiv(N, 128))
        block = (128, 128)
        # Allocate output
        output = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
        # Launch kernel
        matmul_kernel[grid](x, x, output, M, N, K, x.stride(0), x.stride(1), x.stride(1), x.stride(0), x.stride(1), block)
        # Sigmoid
        output = output.to(torch.float32)
        output = output.to(torch.bfloat16)
        # Launch sigmoid kernel
        grid = (triton.cdiv(N, 128),)
        block = (128,)
        sigmoid_kernel[grid](output, output, N, block)
        # Sum along the hidden dimension
        # Launch sum kernel
        grid = (triton.cdiv(M, 128),)
        block = (128,)
        sum_kernel[grid](output, output, M, block)
        # Cast to original dtype
        output = output.to(x.dtype)
        return output