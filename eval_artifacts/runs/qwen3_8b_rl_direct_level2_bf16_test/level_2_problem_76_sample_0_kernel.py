import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + Add + ReLU CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_add_relu_kernel(
    const float* A, const float* B, float* C, const float* bias, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load B^T into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sdata[i] = B[i * N + threadIdx.y];
    }
    __syncthreads();

    // Compute partial sum
    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += A[row * K + i] * sdata[i];
    }

    // Add bias and apply ReLU
    C[row * N + threadIdx.y] = fmaxf(sum + bias[threadIdx.y], 0.0f);
}

torch::Tensor gemm_add_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    auto C = torch::empty({M, N}, A.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size, N);

    size_t shared_mem_size = K * sizeof(float);
    gemm_add_relu_kernel<<<grid, block, shared_mem_size>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        bias.data_ptr<float>(), M, K, N
    );

    return C;
}
"""

cpp_src = """
torch::Tensor gemm_add_relu_cuda(torch::Tensor A, torch::Tensor B, torch::Tensor bias);
"""

# Load the CUDA extension
gemm_add_relu = load_inline(
    name='gemm_add_relu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_add_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return gemm_add_relu.gemm_add_relu_cuda(
            self.gemm.weight, self.bias, self.gemm.weight.size(0)
        )