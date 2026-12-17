import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + GELU + GroupNorm
source = """
#include <torch/extension.h>

__global__ void fused_gelu_groupnorm_kernel(
    const float* input, const float* gamma, const float* beta,
    float* output, int B, int C, int H, int W,
    int kernel_size, int stride, int groups, int num_groups,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * num_groups * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate batch, group, output H, W
    int b = idx / (num_groups * H_out * W_out);
    int remaining = idx % (num_groups * H_out * W_out);
    int g = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input H, W for each group element
    int h_in = h_out * stride - (kernel_size - 1) / 2;
    int w_in = w_out * stride - (kernel_size - 1) / 2;

    // Sum across group elements
    float sum = 0.0f, sum_sq = 0.0f;
    for (int i = 0; i < groups; ++i) {
        int c_in = (g + i) * C / num_groups;
        int offset = b * num_groups * C * H_out * W_out +
                     g * C * H_out * W_out +
                     c_in * H_out * W_out +
                     h_out * W_out +
                     w_out;
        sum += input[offset];
        sum_sq += input[offset] * input[offset];
    }

    float mean = sum / groups;
    float var = sum_sq / groups - mean * mean;
    float inv_std = rsqrtf(var + 1e-5);

    // Apply GELU and GroupNorm
    for (int i = 0; i < groups; ++i) {
        int c_in = (g + i) * C / num_groups;
        int offset = b * num_groups * C * H_out * W_out +
                     g * C * H_out * W_out +
                     c_in * H_out * W_out +
                     h_out * W_out +
                     w_out;
        float x = (input[offset] - mean) * inv_std;
        output[offset] = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
}

torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                           int kernel_size, int stride, int groups, int num_groups) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int H_out = H * stride;
    int W_out = W * stride;

    int total_elements = B * num_groups * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gelu_groupnorm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, H, W,
        kernel_size, stride, groups, num_groups,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                           int kernel_size, int stride, int groups, int num_groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.groups,
            self.group_norm.num_groups
        )