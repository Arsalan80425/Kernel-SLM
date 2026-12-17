import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Conv2d
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_h,
    int kernel_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (index >= total_elements) return;

    int b = index / (out_channels * output_h * output_w);
    int remaining = index % (out_channels * output_h * output_w);
    int c_out = remaining / (output_h * output_w);
    remaining = remaining % (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int ch_out = 0; ch_out < out_channels; ++ch_out) {
        int c_in = ch_out * in_channels / out_channels;
        int start_c_in = c_in * in_channels / out_channels;
        for (int h = 0; h < kernel_h; ++h) {
            int input_h_start = start_h + h * dilation_h;
            for (int w = 0; w < kernel_w; ++w) {
                int input_w_start = start_w + w * dilation_w;
                if (input_h_start >= 0 && input_h_start < input_h &&
                    input_w_start >= 0 && input_w_start < input_w) {
                    int input_idx = b * in_channels * input_h * input_w +
                                    (start_c_in + ch_out) * input_h * input_w +
                                    input_h_start * input_w +
                                    input_w_start;
                    sum += input[input_idx] * weight[ch_out * in_channels * kernel_h * kernel_w +
                                                    (start_c_in + ch_out) * kernel_h * kernel_w +
                                                    h * kernel_w + w];
                }
            }
        }
    }
    output[index] = sum;
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(0);
    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_h,
        kernel_w,
        input_h,
        input_w,
        output_h,
        output_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv2d_cuda = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_cuda.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1]
        )