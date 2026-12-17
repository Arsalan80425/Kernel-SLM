import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + bias + ReLU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_add_bias_relu_kernel(const float* A, const float* B, const float* bias, float* output, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int col = blockIdx.y;
    int tid = threadIdx.x;

    // Load A and B into shared memory
    if (row < M && tid < K) {
        sdata[tid] = A[row * K + tid];
    } else {
        sdata[tid] = 0.0f;
    }
    if (col < N && tid < K) {
        sdata[tid + blockDim.x] = B[tid * N + col];
    } else {
        sdata[tid + blockDim.x] = 0.0f;
    }
    __syncthreads();

    // Compute matrix multiplication
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        sum += sdata[i] * sdata[i + blockDim.x];
    }

    // Add bias and apply ReLU
    if (row < M && col < N) {
        output[row * N + col] = fmaxf(sum + bias[col], 0.0f);
    }
}

torch::Tensor gemm_add_bias_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto output = torch::empty({M, N}, A.options());

    int block_size = 256;
    dim3 grid(M, N);
    dim3 block(block_size);

    size_t shared_mem_size = 2 * block_size * sizeof(float);

    gemm_add_bias_relu_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_add_bias_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_add_bias_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.gemm_add_bias_relu_cuda(self.gemm.weight, x, self.bias)