import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused matmul, scaling, and residual addition CUDA kernel
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_matmul_scale_add_kernel(
    const float* weight,
    const float* bias,
    const float* x,
    float* output,
    int M,
    int K,
    int N,
    float scaling_factor
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= M) return;

    // Load bias into shared memory
    float* bias_ptr = smem;
    *bias_ptr = bias[0];
    __syncthreads();

    // Compute matrix multiplication
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float val = x[row * K + k] * weight[k * N + threadIdx.y];
        sum += val;
    }
    sum += bias[0];

    // Apply scaling and add residual
    output[row * N + threadIdx.y] = (sum * scaling_factor) + sum;
}

torch::Tensor fused_matmul_scale_add_cuda(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    int M = x.size(0);
    int K = x.size(1);
    int N = weight.size(0);

    auto output = torch::empty({M, N}, x.options());

    int block_size = 256;
    dim3 grid(M);
    dim3 block(block_size, N);

    size_t shared_mem_size = sizeof(float) * block_size;

    fused_matmul_scale_add_kernel<<<grid, block, shared_mem_size>>>(
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        x.data_ptr<float>(),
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
torch::Tensor fused_matmul_scale_add_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scaling_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_matmul_scale_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_matmul_scale_add_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor
        )