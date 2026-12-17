import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scaling, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gemm_scale_leaky_relu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int M, int K, int N, float multiplier, float negative_slope) {
    
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    if (row >= M) return;

    // Load weight and bias
    float* weight_ptr = sdata;
    float* bias_ptr = sdata + K;
    for (int i = tid; i < K; i += blockDim.x) {
        weight_ptr[i] = weight[i * N];
        bias_ptr[i] = bias[i];
    }
    __syncthreads();

    // Compute GEMM
    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        sum += input[row * K + k] * weight_ptr[k * N];
    }
    sum += bias_ptr[tid];

    // Apply scaling and LeakyReLU
    output[row * N + tid] = (sum * multiplier) * (sum > 0.0f ? 1.0f : negative_slope);
}

torch::Tensor gemm_scale_leaky_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    float multiplier, float negative_slope) {
    
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);
    
    auto output = torch::empty({M, N}, input.options());
    
    const int block_size = 256;
    dim3 grid(M);
    size_t shared_mem_size = K * sizeof(float) * 2;
    
    gemm_scale_leaky_relu_kernel<<<grid, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, K, N,
        multiplier, negative_slope
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor gemm_scale_leaky_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float multiplier, float negative_slope);
"""

# Load CUDA extension
gemm_ext = load_inline(
    name='gemm_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gemm_scale_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        return gemm_ext.gemm_scale_leaky_relu_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.multiplier, self.leaky_relu.negative_slope
        )