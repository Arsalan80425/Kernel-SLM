import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused GELU + GroupNorm
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void gelu_groupnorm_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int B, int C, int H, int W,
    int num_groups, int group_size,
    float eps
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * H * W;
    
    if (index >= total_elements) return;

    // Calculate 4D indices
    int b = index / (C * H * W);
    int remainder = index % (C * H * W);
    int c = remainder / (H * W);
    remainder %= H * W;
    int h = remainder / W;
    int w = remainder % W;

    // Calculate group and channel within group
    int g = c / num_groups;
    int c_in_group = c % num_groups;

    // Calculate group sum and sum of squares
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int c_in_group_i = (c_in_group + i) % num_groups;
        int c_total = g * num_groups + c_in_group_i;
        int idx = b * C * H * W + c_total * H * W + h * W + w;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    float mean = sum / group_size;
    float var = sum_sq / group_size - mean * mean;
    float inv_std = rsqrtf(var + eps);

    // Apply GELU and normalization
    float normalized = (input[index] - mean) * inv_std;
    output[index] = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
    output[index] = output[index] * gamma[c] + beta[c];
}

torch::Tensor gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups,
    float eps
) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_elements = B * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    gelu_groupnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        B, C, H, W,
        num_groups,
        group_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor gelu_groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
gelu_groupnorm = load_inline(
    name='gelu_groupnorm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        return gelu_groupnorm.gelu_groupnorm_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups,
            self.group_norm.eps
        )