import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, BatchNorm, GELU, and ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_gemm_bn_gelu_relu_kernel(
    const float* weight, const float* bias, const float* input,
    float* output, const float* bn_weight, const float* bn_bias,
    float eps, int M, int K, int N) {
    
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load input and weight into shared memory
    float* input_shared = sdata;
    float* weight_shared = sdata + blockDim.x * 32;

    // Load input row
    for (int i = tid; i < K; i += blockDim.x) {
        input_shared[i] = input[row * K + i];
    }

    // Load weight column
    for (int i = tid; i < M; i += blockDim.x) {
        weight_shared[i] = weight[i * N + col];
    }

    __syncthreads();

    // Compute GEMM
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        sum += input_shared[i] * weight_shared[i];
    }

    // Apply BatchNorm
    float inv_std = 1.0f / sqrtf((sum - bn_bias[row]) * (sum - bn_bias[row]) + eps);
    float bn_val = (sum - bn_bias[row]) * inv_std * bn_weight[row] + bn_bias[row];

    // Apply GELU and ReLU
    float gelu = 0.5f * bn_val * (1.0f + tanhf(0.7978845608f * (bn_val + 0.044715f * bn_val * bn_val * bn_val)));
    output[row * N + col] = gelu > 0 ? gelu : 0.0f;
}

torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, float eps) {
    
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;

    fused_gemm_bn_gelu_relu_kernel<<<grid_size, block_size, 256 * 32 * sizeof(float)>>>(
        weight.data_ptr<float>(), bias.data_ptr<float>(), input.data_ptr<float>(),
        output.data_ptr<float>(), bn_weight.data_ptr<float>(), bn_bias.data_ptr<float>(),
        eps, M, K, N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bn_gelu_relu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor bn_weight, torch::Tensor bn_bias, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bn_gelu_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)

    def forward(self, x):
        return fused_ops.fused_gemm_bn_gelu_relu_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.batch_norm.weight, self.batch_norm.bias, self.batch_norm.eps
        )