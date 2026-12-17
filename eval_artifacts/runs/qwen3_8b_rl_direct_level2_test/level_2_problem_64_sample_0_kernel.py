import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused linear, logsumexp, leaky_relu, gelu operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

__global__ void fused_activation_kernel(const float* input, float* output, int num_elements, float negative_slope, float gelu_scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        // LogSumExp
        x = logf(expf(x) + 1.0f);
        // LeakyReLU
        x = fmaxf(negative_slope * x, x);
        x = fmaxf(negative_slope * x, x);
        // GELU
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        x = gelu_scale * gelu;
        x = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = x;
    }
}

torch::Tensor fused_activation_cuda(torch::Tensor input, float negative_slope, float gelu_scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements, negative_slope, gelu_scale);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, float negative_slope, float gelu_scale);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, x):
        x = self.linear(x)
        x = fused_ops.fused_activation_cuda(x, 0.01, 1.0)
        return x