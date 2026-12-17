import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused linear, Swish, and scaling operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_linear_swish_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int M,
    int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K) return;

    int m = idx / K;
    int k = idx % K;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        sum += input[m * K + i] * weight[i];
    }

    sum += bias[k];
    float swish = sum * (1.0f / (1.0f + expf(-sum)));
    output[idx] = swish * scaling_factor;
}

torch::Tensor fused_linear_swish_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor
) {
    TORCH_CHECK(input.dim() == 2, "Input must be 2D");
    TORCH_CHECK(weight.dim() == 2, "Weight must be 2D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(input.size(1) == weight.size(0), "Incompatible dimensions");

    int M = input.size(0);
    int K = weight.size(1);
    auto output = torch::empty({M, K}, input.options());

    int total_elements = M * K;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_linear_swish_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        M,
        K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_linear_swish_scale_cuda(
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
    functions=['fused_linear_swish_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_linear_swish_scale_cuda(
            x,
            self.matmul.weight,
            self.matmul.bias,
            self.scaling_factor
        )