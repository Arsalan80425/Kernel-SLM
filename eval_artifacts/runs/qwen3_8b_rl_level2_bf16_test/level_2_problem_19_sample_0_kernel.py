import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GELU + GroupNorm
source = """
#include <torch/extension.h>

__global__ void gelu_group_norm_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    int num_groups, int channels_per_group,
    int height, int width,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (channels_per_group * height * width);
    int c = (idx / (height * width)) % channels_per_group;
    int h = (idx / width) % height;
    int w = idx % width;

    float sum = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        int group_idx = n * num_groups * channels_per_group * height * width +
                        g * channels_per_group * height * width +
                        c * height * width +
                        h * width + w;
        sum += input[group_idx];
    }
    float mean = sum / num_groups;
    float sum_sq = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        int group_idx = n * num_groups * channels_per_group * height * width +
                        g * channels_per_group * height * width +
                        c * height * width +
                        h * width + w;
        sum_sq += (input[group_idx] - mean) * (input[group_idx] - mean);
    }
    float inv_std = rsqrtf(sum_sq / num_groups);

    for (int g = 0; g < num_groups; ++g) {
        int group_idx = n * num_groups * channels_per_group * height * width +
                        g * channels_per_group * height * width +
                        c * height * width +
                        h * width + w;
        float x = input[group_idx] - mean;
        float gelu = x * 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[group_idx] = gelu * gamma[g] * inv_std + beta[g];
    }
}

torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int channels_per_group = channels / num_groups;

    auto output = torch::empty_like(input);
    int num_elements = input.numel();

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    gelu_group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        num_groups,
        channels_per_group,
        height,
        width,
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups
);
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
        x = self.conv_transpose(x)
        return fused_ops.fused_gelu_groupnorm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups)