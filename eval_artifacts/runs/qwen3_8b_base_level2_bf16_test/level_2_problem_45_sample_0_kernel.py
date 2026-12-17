import torch
import torch.nn as nn
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

# Triton kernel for matrix multiplication (GEMM)
@triton.jit
def gemm_kernel(A, B, C, M, N, K, strideA, strideB, strideC, alpha, beta):
    # Each thread computes one element of C
    i = tl.program_id(0)
    j = tl.program_id(1)
    acc = tl.zeros((1,), dtype=tl.float32)
    for k in range(K):
        a = tl.load(A + i * strideA + k * K)
        b = tl.load(B + k * K + j * strideB)
        acc += a * b
    C[i * strideC + j] = acc * alpha + beta * tl.load(C + i * strideC + j)

# Triton kernel for sigmoid
@triton.jit
def sigmoid_kernel(x, y, N):
    i = tl.program_id(0)
    mask = i < N
    x_i = tl.load(x + i, mask=mask)
    y_i = 1.0 / (1.0 + tl.exp(-x_i))
    tl.store(y + i, y_i, mask=mask)

# Triton kernel for log-sum-exp
@triton.jit
def logsumexp_kernel(x, y, N):
    i = tl.program_id(0)
    mask = i < N
    x_i = tl.load(x + i, mask=mask)
    max_val = tl.max(x_i, mask=mask)
    sum_exp = tl.sum(tl.exp(x_i - max_val), mask=mask)
    y_i = max_val + tl.math.log(sum_exp)
    tl.store(y + i, y_i, mask=mask)

# Custom CUDA C++ kernel for matrix multiplication (GEMM)
cpp_sources = """
#include <cuda_fp16.h>
#include <cuda_runtime.h>

__global__ void gemm_kernel(float* A, float* B, float* C, int M, int N, int K, int strideA, int strideB, int strideC, float alpha, float beta) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    int j = threadIdx.y + blockIdx.y * blockDim.y;
    if (i >= M || j >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        acc += A[i * strideA + k] * B[k * strideB + j];
    }
    C[i * strideC + j] = acc * alpha + beta * C[i * strideC + j];
}

__global__ void sigmoid_kernel(float* x, float* y, int N) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N) return;
    y[i] = 1.0f / (1.0f + expf(-x[i]));
}

__global__ void logsumexp_kernel(float* x, float* y, int N) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i >= N) return;
    float max_val = -1e30f;
    float sum_exp = 0.0f;
    for (int k = 0; k < N; k++) {
        if (x[k] > max_val) max_val = x[k];
    }
    for (int k = 0; k < N; k++) {
        sum_exp += expf(x[k] - max_val);
    }
    y[i] = max_val + logf(sum_exp);
}
"""

# Load the CUDA C++ kernels
model_new_cuda = load_inline(
    name="model_new_cuda",
    cpp_sources=cpp_sources,
    functions=[
        "gemm_kernel",
        "sigmoid_kernel",
        "logsumexp_kernel"
    ],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

    def forward(self, x):
        # Ensure input is in BF16
        x = x.to(torch.bfloat16)
        # First linear layer (GEMM)
        A = torch.randn(self.input_size, self.hidden_size, dtype=torch.bfloat16, device=x.device)
        B = torch.randn(self.hidden_size, self.output_size, dtype=torch.bfloat16, device=x.device)
        C = torch.zeros(x.shape[0], self.output_size, dtype=torch.bfloat16, device=x.device)
        # Launch GEMM kernel
        grid = (triton.cdiv(self.output_size, 128), triton.cdiv(x.shape[0], 128))
        gemm_kernel[grid](A, B, C, x.shape[0], self.output_size, self.input_size, A.stride(0), B.stride(0), C.stride(0), 1.0, 0.0)
        # Sigmoid activation
        y = torch.zeros(x.shape[0], self.output_size, dtype=torch.bfloat16, device=x.device)
        sigmoid_kernel[grid](C, y, self.output_size)
        # Second linear layer (GEMM)
        A = torch.randn(self.output_size, self.output_size, dtype=torch.bfloat16, device=x.device)
        B = torch.randn(self.output_size, self.output_size, dtype=torch.bfloat16, device=x.device)
        C = torch.zeros(x.shape[0], self.output_size, dtype=torch.bfloat16, device=x.device)
        gemm_kernel[grid](A, B, C, x.shape[0], self.output_size, self.output_size, A.stride(0), B.stride(0), C.stride(0), 1.0, 0.0)
        # LogSumExp over features
        y = torch.zeros(x.shape[0], dtype=torch.bfloat16, device=x.device)
        logsumexp_kernel[grid](C, y, x.shape[0])
        return y