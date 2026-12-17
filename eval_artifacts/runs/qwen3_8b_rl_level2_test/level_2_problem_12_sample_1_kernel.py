import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GEMM, scale, and LeakyReLU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <torch/extension.h>

__global__ void scale_leaky_relu_kernel(const float* input, float multiplier, float negative_slope, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx] * multiplier;
        output[idx] = (val > 0) ? val : val * negative_slope;
    }
}

torch::Tensor scale_leaky_relu_cuda(torch::Tensor input, float multiplier, float negative_slope) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    scale_leaky_relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), multiplier, negative_slope, output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor scale_leaky_relu_cuda(torch::Tensor input, float multiplier, float negative_slope);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['scale_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.leaky_relu = nn.LeakyReLU(negative_slope)

    def forward(self, x):
        x = self.gemm(x)
        x = fused_ops.scale_leaky_relu_cuda(x, self.multiplier, self.leaky_relu.negative_slope)
        return x