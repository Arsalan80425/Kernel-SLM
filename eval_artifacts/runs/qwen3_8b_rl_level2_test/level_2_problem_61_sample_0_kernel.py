import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + ReLU + GroupNorm
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void conv_transpose_relu_group_norm_kernel(
    const float* input,
    float* output,
    int input_batch,
    int input_channels,
    int input_D,
    int input_H,
    int input_W,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int output_D,
    int output_H,
    int output_W,
    int output_channels,
    int groups,
    int spatial_size,
    const float* gamma,
    const float* beta,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_D * output_H * output_W) return;

    int n = idx / (output_channels * output_D * output_H * output_W);
    int c = (idx / (output_D * output_H * output_W)) % output_channels;
    int d = (idx / (output_H * output_W)) % output_D;
    int h = (idx / output_W) % output_H;
    int w = idx % output_W;

    int group_idx = c / groups;
    int group_channels = output_channels / groups;

    float sum = 0.0f;
    for (int i = 0; i < kernel_D; ++i) {
        int in_d = d - i;
        if (in_d < 0 || in_d >= input_D) continue;
        for (int j = 0; j < kernel_H; ++j) {
            int in_h = h - j;
            if (in_h < 0 || in_h >= input_H) continue;
            for (int k = 0; k < kernel_W; ++k) {
                int in_w = w - k;
                if (in_w < 0 || in_w >= input_W) continue;
                int input_idx = n * input_channels * input_D * input_H * input_W +
                                (group_idx * group_channels + (c % groups)) * input_D * input_H * input_W +
                                in_d * input_H * input_W +
                                in_h * input_W +
                                in_w;
                sum += input[input_idx];
            }
        }
    }

    float mean = sum / spatial_size;
    float var = 0.0f;
    for (int i = 0; i < kernel_D; ++i) {
        int in_d = d - i;
        if (in_d < 0 || in_d >= input_D) continue;
        for (int j = 0; j < kernel_H; ++j) {
            int in_h = h - j;
            if (in_h < 0 || in_h >= input_H) continue;
            for (int k = 0; k < kernel_W; ++k) {
                int in_w = w - k;
                if (in_w < 0 || in_w >= input_W) continue;
                int input_idx = n * input_channels * input_D * input_H * input_W +
                                (group_idx * group_channels + (c % groups)) * input_D * input_H * input_W +
                                in_d * input_H * input_W +
                                in_h * input_W +
                                in_w;
                float diff = input[input_idx] - mean;
                var += diff * diff;
            }
        }
    }
    var = var / spatial_size;

    int output_idx = n * output_channels * output_D * output_H * output_W +
                    c * output_D * output_H * output_W +
                    d * output_H * output_W +
                    h * output_W +
                    w;
    float normalized = (input[input_idx] - mean) / sqrtf(var + eps);
    output[output_idx] = fmaxf(0.0f, normalized * gamma[group_idx] + beta[group_idx]);
}

torch::Tensor conv_transpose_relu_group_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");
    TORCH_CHECK(weight.size(0) == bias.size(0), "Weight and bias sizes mismatch");

    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_D = input.size(2);
    int input_H = input.size(3);
    int input_W = input.size(4);

    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;

    int output_D = (input_D + 2 * padding - kernel_D) / stride + 1;
    int output_H = (input_H + 2 * padding - kernel_H) / stride + 1;
    int output_W = (input_W + 2 * padding - kernel_W) / stride + 1;

    int output_channels = weight.size(0);
    int spatial_size = kernel_D * kernel_H * kernel_W;

    auto output = torch::empty({input_batch, output_channels, output_D, output_H, output_W}, input.options());

    int total_elements = input_batch * output_channels * output_D * output_H * output_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_D,
        input_H,
        input_W,
        kernel_D,
        kernel_H,
        kernel_W,
        stride,
        stride,
        stride,
        output_D,
        output_H,
        output_W,
        output_channels,
        groups,
        spatial_size,
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_group_norm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int groups
);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(groups, out_channels)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        groups = self.group_norm.num_groups
        return custom_ops.conv_transpose_relu_group_norm_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            kernel_size,
            stride,
            padding,
            groups
        )