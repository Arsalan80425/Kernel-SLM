import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    const float* multiplier,
    int num_elements,
    float negative_slope,
    float alpha,
    float beta
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] * multiplier[idx];
        val = (val > 0) ? val : negative_slope * val;
        float gelu = 0.5f * val * (1.0f + tanhf(alpha * (val + beta * val * val * val)));
        output[idx] = gelu;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor multiplier, float negative_slope, float alpha, float beta) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        num_elements,
        negative_slope,
        alpha,
        beta
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor multiplier, float negative_slope, float alpha, float beta);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_ops_cuda(x, self.multiplier, self.leaky_relu.negative_slope, self.leaky_relu.alpha, self.leaky_relu.beta)