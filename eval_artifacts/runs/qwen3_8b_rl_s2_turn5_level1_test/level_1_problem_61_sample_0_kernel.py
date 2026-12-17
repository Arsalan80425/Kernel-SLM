import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C,
    int D,
    int H,
    int W,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int channels_per_group
) {
    const int batch_idx = blockIdx.x / channels_per_group;
    const int group_idx = blockIdx.x % channels_per_group;
    const int spatial_idx = blockIdx.y;

    const int input_channels = C / groups;
    const int output_channels = C / groups;

    const int input_d_start = batch_idx * D * input_channels + group_idx * input_channels;
    const int input_h_start = input_d_start * H + spatial_idx;
    const int input_w_start = input_h_start * W + spatial_idx;

    const int output_d_start = batch_idx * D * output_channels + group_idx * output_channels;
    const int output_h_start = output_d_start * H + spatial_idx + padding + output_padding;
    const int output_w_start = output_h_start * W + spatial_idx + padding + output_padding;

    const int kernel_size3 = kernel_size * kernel_size * kernel_size;
    const int kernel_size2 = kernel_size * kernel_size;

    for (int d = 0; d < kernel_size; ++d) {
        for (int h = 0; h < kernel_size; ++h) {
            for (int w = 0; w < kernel_size; ++w) {
                const int input_d = input_d_start + d;
                const int input_h = input_h_start + h;
                const int input_w = input_w_start + w;

                const int output_d = output_d_start + d;
                const int output_h = output_h_start + h;
                const int output_w = output_w_start + w;

                const int input_idx = input_d * H * W + input_h * W + input_w;
                const int weight_idx = d * kernel_size2 + h * kernel_size + w;

                const float val = input[input_idx] * weight[weight_idx];
                output[output_d * H * W + output_h * W + output_w] += val;
            }
        }
    }
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int channels_per_group = C / groups;
    const int output_channels = C / groups;
    const int output_D = D * stride + 2 * padding + output_padding;
    const int output_H = H * stride + 2 * padding + output_padding;
    const int output_W = W * stride + 2 * padding + output_padding;

    torch::Tensor output = torch::empty({N, C, output_D, output_H, output_W}, input.options());

    const dim3 blocks(channels_per_group, 3);
    const dim3 grid(N * channels_per_group);

    conv_transpose3d_kernel<<<grid, blocks>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C,
        D,
        H,
        W,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.groups
        )