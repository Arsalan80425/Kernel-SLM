import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_relu_group_norm_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_size,
    int groups,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= D_out * H_out * W_out * out_channels) return;

    // Calculate output channel and spatial indices
    int n = idx / (D_out * H_out * W_out * out_channels);
    int c_out = (idx / (D_out * H_out * W_out)) % out_channels;
    int d_out = idx / (H_out * W_out * out_channels) % D_out;
    int h_out = idx / (W_out * out_channels) % H_out;
    int w_out = idx % W_out;

    // Calculate input channel and spatial indices
    int c_in = c_out / groups;
    int g = c_out % groups;

    // ConvTranspose3d calculation
    int d_in = d_out - kernel_size + 1;
    int h_in = h_out - kernel_size + 1;
    int w_in = w_out - kernel_size + 1;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int d_in_val = d_in + kd;
                int h_in_val = h_in + kh;
                int w_in_val = w_in + kw;
                if (d_in_val >= 0 && d_in_val < D_in && h_in_val >= 0 && h_in_val < H_in && w_in_val >= 0 && w_in_val < W_in) {
                    int input_idx = n * in_channels * D_in * H_in * W_in +
                                   c_in * D_in * H_in * W_in +
                                   d_in_val * H_in * W_in +
                                   h_in_val * W_in +
                                   w_in_val;
                    sum += input[input_idx] * weight[kd * kernel_size * kernel_size + kh * kernel_size + kw];
                }
            }
        }
    }

    float val = sum + bias[g];
    val = fmaxf(val, 0.0f);

    // GroupNorm calculation
    float mean = 0.0f, variance = 0.0f;
    for (int c = g * groups; c < (g + 1) * groups; ++c) {
        int c_in_val = c / groups;
        int d_in_val = d_out - kernel_size + 1;
        int h_in_val = h_out - kernel_size + 1;
        int w_in_val = w_out - kernel_size + 1;
        if (d_in_val >= 0 && d_in_val < D_in && h_in_val >= 0 && h_in_val < H_in && w_in_val >= 0 && w_in_val < W_in) {
            int input_idx = n * in_channels * D_in * H_in * W_in +
                           c_in_val * D_in * H_in * W_in +
                           d_in_val * H_in * W_in +
                           h_in_val * W_in +
                           w_in_val;
            mean += input[input_idx] * weight[kd * kernel_size * kernel_size + kh * kernel_size + kw];
        }
    }
    mean /= groups;
    for (int c = g * groups; c < (g + 1) * groups; ++c) {
        int c_in_val = c / groups;
        int d_in_val = d_out - kernel_size + 1;
        int h_in_val = h_out - kernel_size + 1;
        int w_in_val = w_out - kernel_size + 1;
        if (d_in_val >= 0 && d_in_val < D_in && h_in_val >= 0 && h_in_val < H_in && w_in_val >= 0 && w_in_val < W_in) {
            int input_idx = n * in_channels * D_in * H_in * W_in +
                           c_in_val * D_in * H_in * W_in +
                           d_in_val * H_in * W_in +
                           h_in_val * W_in +
                           w_in_val;
            float diff = input[input_idx] * weight[kd * kernel_size * kernel_size + kh * kernel_size + kw] - mean;
            variance += diff * diff;
        }
    }
    float inv_std = rsqrtf(variance / groups);

    int output_idx = n * out_channels * D_out * H_out * W_out +
                   c_out * D_out * H_out * W_out +
                   d_out * H_out * W_out +
                   h_out * W_out +
                   w_out;
    output[output_idx] = (val - mean) * inv_std + bias[g];
}

torch::Tensor fused_conv_transpose_relu_group_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int groups,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out
) {
    int total_elements = D_out * H_out * W_out * out_channels;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv_transpose_relu_group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        groups,
        D_in, H_in, W_in,
        D_out, H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_relu_group_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int in_channels,
    int out_channels,
    int kernel_size,
    int groups,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out
);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_relu_group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_transpose_relu_group_norm_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            self.conv_transpose.kernel_size[0],
            self.group_norm.num_groups,
            x.size(2), x.size(3), x.size(4),
            self.conv_transpose.output_size[0], self.conv_transpose.output_size[1], self.conv_transpose.output_size[2]
        )