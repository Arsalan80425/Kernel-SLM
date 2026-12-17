import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int output_padding_h,
    int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height_out * width_out) return;

    int b = idx / (out_channels * height_out * width_out);
    int rem = idx % (out_channels * height_out * width_out);
    int c = rem / (height_out * width_out);
    rem = rem % (height_out * width_out);
    int h_out = rem / width_out;
    int w_out = rem % width_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    int sum = 0;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        if (h_in < 0 || h_in >= height_in) continue;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            if (w_in < 0 || w_in >= width_in) continue;
            int input_idx = b * in_channels * height_in * width_in + c * height_in * width_in + h_in * width_in + w_in;
            int weight_idx = c * kernel_h * kernel_w + kh * kernel_w + kw;
            sum += input[input_idx] * weight[weight_idx];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);
    int out_channels = weight.size(0);
    
    int height_out = (height_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + output_padding_h + 1;
    int width_out = (width_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + output_padding_w + 1;
    
    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());
    
    int total_elements = batch_size * out_channels * height_out * width_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        1,  // dilation_h
        1,  // dilation_w
        output_padding_h,
        output_padding_w
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        return conv_transpose_cuda.conv_transpose2d_cuda(x, self.conv_transpose2d.weight, stride_h, stride_w, padding_h, padding_w, output_padding_h, output_padding_w)