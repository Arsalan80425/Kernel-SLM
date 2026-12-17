import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GEMM + Sigmoid + Scaling + Residual kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_sigmoid_scale_add_kernel(
    const float* weight, const float* bias,
    const float* x, float* output,
    int M, int K, int N, float scaling_factor) {
    
    extern __shared__ float smem[];
    float* shared_weight = smem;
    float* shared_bias = smem + K * sizeof(float);

    int row = blockIdx.x;
    if (row >= M) return;

    // Load bias into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        shared_bias[i] = bias[i];
    }
    __syncthreads();

    // Load weight into shared memory
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        shared_weight[i * N] = weight[i * N];
        shared_weight[i * N + 1] = weight[i * N + 1];
        shared_weight[i * N + 2] = weight[i * N + 2];
        shared_weight[i * N + 3] = weight[i * N + 3];
    }
    __syncthreads();

    // Compute GEMM with bias
    float val = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        val += shared_weight[i * N] * x[i * N] + shared_weight[i * N + 1] * x[i * N + 1] +
               shared_weight[i * N + 2] * x[i * N + 2] + shared_weight[i * N + 3] * x[i * N + 3];
        val += shared_bias[i];
    }

    // Apply sigmoid, scaling, and residual
    val = scaling_factor * (1.0f / (1.0f + expf(-val))) + val;
    output[row] = val;
}

torch::Tensor gemm_sigmoid_scale_add_cuda(
    torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    int block_size = 16;
    int grid_size = M;

    size_t shared_mem_size = (K * 4 + K) * sizeof(float);

    gemm_sigmoid_scale_add_kernel<<<grid_size, block_size, shared_mem_size>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        x.data_ptr<float>(), output.data_ptr<float>(),
        M, K, N, scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gemm_sigmoid_scale_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_sigmoid_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super().__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.gemm_sigmoid_scale_add_cuda(
            x, self.gemm.weight, self.gemm.bias, self.scaling_factor
        )