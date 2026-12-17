import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int batch_size,
    int input_channels,
    int input_height,
    int input_width,
    int output_channels,
    int output_height,
    int output_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * output_channels * output_height * output_width) return;

    int n = index / (output_channels * output_height * output_width);
    int c = (index / (output_height * output_width)) % output_channels;
    int h = (index / output_width) % output_height;
    int w = index % output_width;

    int input_c = c % input_channels;
    int group = c / input_channels;
    int input_offset = n * input_channels * input_height * input_width + group * (input_channels / groups) * input_height * input_width + input_c * input_height * input_width;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h_start = h * stride_h - kh * dilation_h;
        input_h_start = max(input_h_start, padding_h);

        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w_start = w * stride_w - kw * dilation_w;
            input_w_start = max(input_w_start, padding_w);

            int input_h = input_h_start + dilation_h * kh;
            int input_w = input_w_start + dilation_w * kw;

            if (input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                sum += input[input_offset + input_h * input_width + input_w];
            }
        }
    }

    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = input_channels * groups;
    int output_height = (input_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + output_padding_h + 1;
    int output_width = (input_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + output_padding_w + 1;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * output_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_channels,
        input_height,
        input_width,
        output_channels,
        output_height,
        output_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w, int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        groups = self.conv_transpose2d.groups
        return conv_transpose2d.conv_transpose2d_cuda(x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w, dilation_h, dilation_w, groups)