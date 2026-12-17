import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused activation functions and bias addition
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_activations_bias_kernel(const float* input, const float* bias, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        // Compute 5D indices from idx
        int C = input->size(1);
        int D = input->size(2);
        int H = input->size(3);
        int W = input->size(4);

        int n = idx / (C * D * H * W);
        int remaining = idx % (C * D * H * W);
        int c = remaining / (D * H * W);
        remaining = remaining % (D * H * W);
        int d = remaining / (H * W);
        remaining = remaining % (H * W);
        int h = remaining / W;
        int w = remaining % W;

        float val = input[idx];
        val = fmaxf(val, 0.0f);  // ReLU
        val = val > 0 ? val : 0.01f * val;  // LeakyReLU
        val = val * 0.5f * (1.0f + erff(val));  // GELU
        val = 1.0f / (1.0f + expf(-val));  // Sigmoid
        val += bias[c];  // Apply per-channel bias
        output[idx] = val;
    }
}

torch::Tensor fused_activations_bias_cuda(torch::Tensor input, torch::Tensor bias) {
    auto input_contig = input.contiguous();
    auto output = torch::empty_like(input_contig);
    int num_elements = input_contig.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activations_bias_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activations_bias_cuda(torch::Tensor input, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activations_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))  # Maintain original parameter name

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_activations_bias_cuda(x, self.bias)
        return x