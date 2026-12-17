```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for optimized operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

// Fused GEMM + Subtract kernel
__global__ void gemm_subtract_kernel(const float* A, const float* B, const float* bias, float* output, 
                                    int M, int K, int N, float alpha, float beta) {
    int row = blockIdx.x;
    if (row >= M) return;

    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        sum += A[row*K + k] * B[k*N + threadIdx.y];
    }

    if (threadIdx.x == 0) {
        output[row*N + threadIdx.y] = alpha * sum + beta * bias[threadIdx.y];
    }
}

// GlobalAvgPool kernel
__global__ void global_avg_pool_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int c = blockIdx.x;
    if (c >= C) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        for (int j = threadIdx.y; j < W; j += blockDim.y) {
            sum += input[c * H * W + i * W + j];
        }
    }
    sum /= (H * W);

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        output[c] = sum;
    }
}

// LogSumExp kernel
__global__ void logsumexp_kernel(const float* input, float* output, int N) {
    int c = blockIdx.x;
    if (c >= N) return;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < 1; i += blockDim.x) {
        max_val = fmaxf(max_val, input[c]);
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < 1; i += blockDim.x) {
        sum += expf(input[c] - max_val);
    }

    if (threadIdx.x == 0) {
        output[c] = logf(sum) + max_val;
    }
}

// GELU kernel
__global__ void gelu_kernel(const float* input, float* output, int N) {
    int c = blockIdx.x;
    if (c >= N) return;

    float x = input[c];
    float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    output[c] = x * cdf;
}

// ResidualAdd kernel
__global__ void residual_add_kernel(const float* input, const float* residual, float* output, int N) {
    int c = blockIdx.x;
    if (c >= N) return;

    output[c] = input[c] + residual[c];
}

torch::Tensor gemm_subtract_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float alpha, float beta) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);
    auto output = torch::empty({M, N}, A.options());

    int block_size = 32;
    dim3 grid(M);
    dim3 block(block_size, block_size);

    gemm_subtract_kernel<<<grid, block>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N,
        alpha, beta
    );

    return output;
}

torch::Tensor global_avg_pool_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty({C}, input.options());

    dim3 grid(C);
    dim3 block(16, 16);

    global_avg_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    auto output = torch::empty({N}, input.options());

    dim3 grid(N);
    dim3 block(16);

    logsumexp_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N
    );

    return output;
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int N = input.size(0);
    auto output = torch::empty_like(input);

    dim3 grid(N);
    dim3 block(1);

    gelu_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N
    );

    return output;
}

torch::Tensor residual_add_cuda(torch::Tensor input, torch::Tensor residual) {
    int N = input.size(0);
    auto output = torch::empty_like(input);

    dim3 grid(N);
    dim3 block(1);

    residual_add_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        residual.data_ptr<float>(),
        output.data_ptr<float>(),
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_subtract_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias, float alpha, float beta);
torch::Tensor global_avg_pool_cuda(torch::Tensor input);
torch::Tensor logsumexp_cuda(torch::Tensor input);
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor residual_add_cuda(torch::Tensor input, torch::Tensor residual);
"""

# Compile and load CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=[
        'gemm_subtract_cuda',
        'global_avg_pool_cuda',
        'logsumexp_cuda',
        'gelu_cuda',
        'residual_add_cuda'
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))

    def forward(self, x):
        original_x = x.clone().detach()
        # Fused GEMM + Subtract
        x = custom_ops.gemm_subtract_cuda(
            self.gemm.weight, self.gemm.bias, self.gemm.bias, 1.0, 1.0
        )
        x = custom_ops.gemm_subtract_cuda(
            self.gemm.weight, self.gemm.bias, self.subtract, 1.0, 0.0
        )
        # GlobalAvgPool
        x = custom_ops.global_avg_pool_cuda(x)
        # LogSumExp
        x = custom_ops.logsumexp_cuda(x)
        # GELU
        x = custom_ops.gelu_cuda(x)
        # ResidualAdd
        x