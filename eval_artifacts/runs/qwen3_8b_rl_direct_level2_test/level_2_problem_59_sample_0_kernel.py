import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused CUDA kernel for matmul, Swish, and scaling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_swish_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M,
    int K,
    int N,
    float scaling_factor
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    // Load weight and bias into shared memory
    float* weight_shared = smem;
    float* bias_shared = smem + blockDim.x;

    for (int i = tid; i < K; i += blockDim.x) {
        weight_shared[i] = weight[i * N + row];
    }
    for (int i = tid; i < N; i += blockDim.x) {
        bias_shared[i] = bias[i];
    }
    __syncthreads();

    // Compute partial sums
    float sum = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        float val = input[row * K + i] * weight_shared[i];
        sum += val;
    }
    sum += bias_shared[row];

    // Apply Swish and scaling
    float swish = sum * (1.0f / (1.0f + expf(-sum)));
    output[row * N + tid] = swish * scaling_factor;
}

torch::Tensor fused_matmul_swish_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int M = input.size(0);
    int K = input.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, input.options());

    int block_size = 256;
    int grid_size = M;
    size_t shared_mem_size = (K + N) * sizeof(float);

    fused_matmul_swish_scale_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        K,
        N,
        scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_matmul_swish_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_swish_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_swish_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor
        )