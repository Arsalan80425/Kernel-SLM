import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups,
    int spatial_size
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * spatial_size) return;

    int batch = index / (out_channels * spatial_size);
    int remaining = index % (out_channels * spatial_size);
    int channel = remaining / spatial_size;
    int spatial = remaining % spatial_size;

    int spatial_idx = spatial;
    int out_d = spatial_idx / (kernel_h * kernel_w);
    int rem = spatial_idx % (kernel_h * kernel_w);
    int out_h = rem / kernel_w;
    int out_w = rem % kernel_w;

    int input_d_start = out_d * stride_d - padding_d;
    int input_h_start = out_h * stride_h - padding_h;
    int input_w_start = out_w * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_d = input_d_start + kd;
                int input_h = input_h_start + kh;
                int input_w = input_w_start + kw;

                if (input_d >= 0 && input_d < input.size(2) &&
                    input_h >= 0 && input_h < input.size(3) &&
                    input_w >= 0 && input_w < input.size(4)) {

                    int input_channel = (channel * in_channels) / out_channels;
                    int weight_offset = (channel % groups) * in_channels * kernel_d * kernel_h * kernel_w +
                                        (input_channel / groups) * kernel_d * kernel_h * kernel_w;

                    sum += input[input_d][input_channel][input_h][input_w] * weight[weight_offset + kd * kernel_h * kernel_w + kh * kernel_w + kw];
                }
            }
        }
    }

    output[batch * out_channels * spatial_size + channel * spatial_size + spatial] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups
) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();

    int batch_size = input_sizes[0];
    int in_channels = input_sizes[1];
    int kernel_d = weight_sizes[2];
    int kernel_h = weight_sizes[3];
    int kernel_w = weight_sizes[4];
    int out_channels = weight_sizes[0];
    int spatial_size = input_sizes[3] * input_sizes[4];

    int output_d = (input_sizes[2] - kernel_d + 2 * padding_d + output_padding_d) / stride_d + 1;
    int output_h = (input_sizes[3] - kernel_h + 2 * padding_h + output_padding_h) / stride_h + 1;
    int output_w = (input_sizes[4] - kernel_w + 2 * padding_w + output_padding_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups,
        output_d * output_h * output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, int output_padding_w, int groups);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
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
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.output_padding[1],
            self.conv_transpose3d.output_padding[2],
            self.conv_transpose3d.groups
        )