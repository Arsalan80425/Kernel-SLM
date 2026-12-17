import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_groupnorm_scale_maxpool_clamp_kernel(
    const float* input, const float* weight, const float* bias,
    const float* scale, float* output,
    int N, int C_in, int H_in, W_in, int kernel_size, int stride, int padding,
    int C_out, int H_out, W_out, int num_groups, int G, int H_out_kernel, int W_out_kernel,
    float clamp_min, float clamp_max
) {
    const int batch_idx = blockIdx.x;
    const int group_idx = blockIdx.y;
    const int spatial_idx = blockIdx.z;

    const int C = C_out;
    const int H_out = H_out_kernel;
    const int W_out = W_out_kernel;

    const int c_in = C_in;
    const int kernel_size_s = kernel_size;
    const int stride_s = stride;
    const int padding_s = padding;

    const int c_out_per_group = C_out / num_groups;

    const int group_offset = group_idx * c_out_per_group;
    const int c_out_start = group_offset;
    const int c_out_end = group_offset + c_out_per_group;

    const int h_out = spatial_idx / W_out;
    const int w_out = spatial_idx % W_out;

    const int h_in_start = h_out * stride_s - padding_s;
    const int w_in_start = w_out * stride_s - padding_s;

    const int h_in_end = h_in_start + kernel_size_s;
    const int w_in_end = w_in_start + kernel_size_s;

    float sum_sq = 0.0f;
    float max_val = -INFINITY;

    for (int c_out = c_out_start; c_out < c_out_end; ++c_out) {
        const int c_in_group = c_out % c_in;
        const int h_in = h_out * stride_s - padding_s;
        const int w_in = w_out * stride_s - padding_s;

        const int input_offset = batch_idx * c_in * H_in * W_in +
                               c_in_group * H_in * W_in +
                               h_in * W_in +
                               w_in;

        const float val = input[input_offset];

        max_val = fmaxf(max_val, val);
        sum_sq += val * val;
    }

    const float mean = max_val;
    const float variance = sum_sq / c_out_per_group;
    const float inv_std = rsqrtf(variance + 1e-5);

    for (int c_out = c_out_start; c_out < c_out_end; ++c_out) {
        const int c_in_group = c_out % c_in;
        const int h_in = h_out * stride_s - padding_s;
        const int w_in = w_out * stride_s - padding_s;

        const int input_offset = batch_idx * c_in * H_in * W_in +
                               c_in_group * H_in * W_in +
                               h_in * W_in +
                               w_in;

        const float val = input[input_offset];

        const float normalized = (val - mean) * inv_std;
        const float scaled = normalized * scale[c_out];
        const float clamped = fminf(fmaxf(scaled, clamp_min), clamp_max);

        const int output_offset = batch_idx * C_out * H_out * W_out +
                                 c_out * H_out * W_out +
                                 h_out * W_out +
                                 w_out;

        output[output_offset] = clamped;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor scale, int kernel_size, int stride, int padding,
    int num_groups, float clamp_min, float clamp_max
) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int H_in = input.size(2);
    const int W_in = input.size(3);

    const int kernel_size_s = kernel_size;
    const int stride_s = stride;
    const int padding_s = padding;

    const int C_out = weight.size(0);
    const int H_out = (H_in + 2 * padding_s - kernel_size_s) / stride_s + 1;
    const int W_out = (W_in + 2 * padding_s - kernel_size_s) / stride_s + 1;

    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const dim3 grid(N, num_groups, H_out * W_out);
    const dim3 block(256);

    fused_conv_groupnorm_scale_maxpool_clamp_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scale.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in, kernel_size_s, stride_s, padding_s,
        C_out, H_out, W_out, num_groups, C_out, H_out, W_out,
        clamp_min, clamp_max
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                             torch::Tensor scale, int kernel_size, int stride, int padding,
                             int num_groups, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        num_groups = self.group_norm.num_groups
        clamp_min = self.clamp_min
        clamp_max = self.clamp_max

        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.scale,
            kernel_size,
            stride,
            padding,
            num_groups,
            clamp_min,
            clamp_max
        )