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
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;
    int c_in = c_out * in_channels / out_channels;

    int h_out = (b * out_channels + c_out) / in_channels;
    int w_out = (b * out_channels + c_out) % in_channels;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in_start = h_out * stride_h - padding_h - kh * dilation_h;
        if (h_in_start < 0) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in_start = w_out * stride_w - padding_w - kw * dilation_w;
            if (w_in_start < 0) continue;

            int h_in = h_in_start;
            int w_in = w_in_start;

            if (h_in >= 0 && w_in >= 0 && h_in < input->size(2) && w_in < input->size(3)) {
                int input_idx = b * in_channels * input->size(2) * input->size(3) +
                                c_in * input->size(2) * input->size(3) +
                                h_in * input->size(3) +
                                w_in;
                sum += input[input_idx] * weight[c_out * in_channels * kernel_h * kernel_w +
                                                  c_in * kernel_h * kernel_w +
                                                  kh * kernel_w +
                                                  kw];
            }
        }
    }

    int output_idx = b * out_channels * input->size(2) * input->size(3) +
                     c_out * input->size(2) * input->size(3) +
                     h_out * input->size(3) +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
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
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
conv_transpose2d_extension = load_inline(
    name='conv_transpose2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_extension.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.dilation[0],
            self.conv_transpose2d.dilation[1],
            self.conv_transpose2d.groups
        )