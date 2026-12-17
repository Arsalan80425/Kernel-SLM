import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM + bias + ReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_gemm_bias_relu_kernel(const float* input, const float* weight, const float* bias, float* output, int M, int K, int N) {
    extern __shared__ float sdata[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Compute GEMM sum
    float sum = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        sum += input[row * K + k] * weight[k * N + tid];
    }

    // Load bias and apply ReLU
    sdata[tid] = fmaxf(sum + bias[tid], 0.0f);
    __syncthreads();

    // Write output
    output[row * N + tid] = sdata[tid];
}

torch::Tensor fused_gemm_bias_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    const int block_size = 256;
    int num_blocks = M;

    fused_gemm_bias_relu_kernel<<<num_blocks, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gemm_bias_relu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gemm_bias_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_gemm_bias_relu_cuda(x, self.gemm.weight, self.bias)