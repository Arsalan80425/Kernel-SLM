import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_height,
    int input_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_h * output_w) return;

    int b = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int input_h_start = h_out * stride_h - padding_h;
        int input_w_start = w_out * stride_w - padding_w;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = b * in_channels * input_height * input_width +
                                c_in * input_height * input_width +
                                input_h * input_width +
                                input_w;
                int weight_idx = c_out * in_channels * kernel_h * kernel_w +
                                 c_in * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int stride_h = stride[0];
    int stride_w = stride[1];
    int padding_h = padding[0];
    int padding_w = padding[1];

    int output_h = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, weight.size(0), output_h, output_w}, input.options());

    int total_elements = batch_size * weight.size(0) * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        weight.size(0),
        input_height,
        input_width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_h,
        output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> stride, std::vector<int64_t> padding);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride,
            self.conv_transpose2d.padding
        )