import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel and wrapper for ConvTranspose3d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void conv_transpose3d_kernel(
    const float* input, const float* weight, float* output,
    int batch_size, int groups,
    int input_channels, int input_depth, int input_height, int input_width,
    int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int out_pad_d, int out_pad_h, int out_pad_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) return;

    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    int input_c = c * input_channels / output_channels;
    int input_d_start = d * stride_d - pad_d;
    int input_h_start = h * stride_h - pad_h;
    int input_w_start = w * stride_w - pad_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= input_depth) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = input_c * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                int weight_idx = c * input_channels * kernel_d * kernel_h * kernel_w +
                                 input_c * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    int output_idx = n * output_channels * output_depth * output_height * output_width +
                     c * output_depth * output_height * output_width +
                     d * output_height * output_width +
                     h * output_width +
                     w;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input, torch::Tensor weight,
    std::vector<int64_t> output_size,
    std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = weight.size(0);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);

    int output_depth = output_size[0];
    int output_height = output_size[1];
    int output_width = output_size[2];

    int stride_d = stride.size() > 0 ? stride[0] : 1;
    int stride_h = stride.size() > 1 ? stride[1] : 1;
    int stride_w = stride.size() > 2 ? stride[2] : 1;

    int pad_d = padding.size() > 0 ? padding[0] : 0;
    int pad_h = padding.size() > 1 ? padding[1] : 0;
    int pad_w = padding.size() > 2 ? padding[2] : 0;

    int out_pad_d = output_padding.size() > 0 ? output_padding[0] : 0;
    int out_pad_h = output_padding.size() > 1 ? output_padding[1] : 0;
    int out_pad_w = output_padding.size() > 2 ? output_padding[2] : 0;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * output_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        input_channels / output_channels,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_channels,
        output_depth,
        output_height,
        output_width,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        pad_d,
        pad_h,
        pad_w,
        out_pad_d,
        out_pad_h,
        out_pad_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> output_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = [self.conv_transpose3d.output_size(x.size(2), x.size(3), x.size(4))]
        stride = list(self.conv_transpose3d.stride)
        padding = list(self.conv_transpose3d.padding)
        output_padding = list(self.conv_transpose3d.output_padding)
        return conv_transpose3d.conv_transpose3d_cuda(x, self.conv_transpose3d.weight, output_size, stride, padding, output_padding)