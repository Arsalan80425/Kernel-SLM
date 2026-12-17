import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    int in_channels,
    int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int batch_size, int input_d, int input_h, int input_w,
    int output_d, int output_h, int output_w
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= batch_size * out_channels * output_d * output_h * output_w) return;

    int b = tid / (out_channels * output_d * output_h * output_w);
    int remainder = tid % (out_channels * output_d * output_h * output_w);
    int c = remainder / (output_d * output_h * output_w);
    remainder = remainder % (output_d * output_h * output_w);
    int d_out = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int h_out = remainder / output_w;
    int w_out = remainder % output_w;

    int d_in_start = (d_out - kernel_d) * stride_d + padding_d - output_padding_d;
    int h_in_start = (h_out - kernel_h) * stride_h + padding_h - output_padding_h;
    int w_in_start = (w_out - kernel_w) * stride_w + padding_w - output_padding_w;

    if (d_in_start < 0 || d_in_start >= input_d || h_in_start < 0 || h_in_start >= input_h || w_in_start < 0 || w_in_start >= input_w) {
        output[tid] = 0.0f;
        return;
    }

    int d_in = d_in_start;
    int h_in = h_in_start;
    int w_in = w_in_start;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int d_in_ = d_in + kd;
                int h_in_ = h_in + kh;
                int w_in_ = w_in + kw;

                if (d_in_ >= 0 && d_in_ < input_d && h_in_ >= 0 && h_in_ < input_h && w_in_ >= 0 && w_in_ < input_w) {
                    int input_idx = b * in_channels * input_d * input_h * input_w +
                                    c * input_d * input_h * input_w +
                                    d_in_ * input_h * input_w +
                                    h_in_ * input_w +
                                    w_in_;
                    sum += input[input_idx];
                }
            }
        }
    }
    output[tid] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    int in_channels,
    int out_channels,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding
) {
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];
    int stride_d = stride[0];
    int stride_h = stride[1];
    int stride_w = stride[2];
    int padding_d = padding[0];
    int padding_h = padding[1];
    int padding_w = padding[2];
    int output_padding_d = output_padding[0];
    int output_padding_h = output_padding[1];
    int output_padding_w = output_padding[2];

    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int output_d = (input_d - kernel_d + 2 * padding_d + output_padding_d) / stride_d + 1;
    int output_h = (input_h - kernel_h + 2 * padding_h + output_padding_h) / stride_h + 1;
    int output_w = (input_w - kernel_w + 2 * padding_w + output_padding_w) / stride_w + 1;

    auto output = torch::empty({input.size(0), out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        input.size(0),
        input_d, input_h, input_w,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, int in_channels, int out_channels, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> output_padding);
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
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.in_channels,
            self.conv_transpose3d.out_channels,
            self.conv_transpose3d.kernel_size,
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding
        )