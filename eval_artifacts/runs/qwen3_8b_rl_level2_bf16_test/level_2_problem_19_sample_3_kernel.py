import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GELU + GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void fused_gelu_groupnorm_kernel(
    const float *input,
    float *output,
    const float *gamma,
    const float *beta,
    int num_groups,
    int channels_per_group,
    int height,
    int width,
    int spatial_size,
    int total_output_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_output_elements) return;

    // Calculate output channel and spatial position
    int c = (idx / spatial_size) % channels_per_group;
    int h = (idx / spatial_size) / channels_per_group;
    int w = idx % spatial_size;

    // Compute group mean and variance
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < spatial_size; ++i) {
        int input_idx = ((h * width + w) * channels_per_group + c) * spatial_size + i;
        float val = input[input_idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / spatial_size;
    float var = (sum_sq / spatial_size) - (mean * mean);

    // Apply GELU and GroupNorm
    float inv_std = rsqrtf(var + 1e-5);
    for (int i = 0; i < spatial_size; ++i) {
        int input_idx = ((h * width + w) * channels_per_group + c) * spatial_size + i;
        float val = input[input_idx];
        float normalized = (val - mean) * inv_std;
        float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        output[input_idx] = (gamma[c] * gelu + beta[c]) * normalized;
    }
}

torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    int channels_per_group
) {
    auto output = torch::empty_like(input);
    int spatial_size = input.size(2) * input.size(3);
    int total_elements = input.numel();

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gelu_groupnorm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        num_groups,
        channels_per_group,
        input.size(2),
        input.size(3),
        spatial_size,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, int channels_per_group);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        return fused_ops.fused_gelu_groupnorm_cuda(
            self.conv_transpose(x),
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.num_channels // self.group_norm.num_groups
        )