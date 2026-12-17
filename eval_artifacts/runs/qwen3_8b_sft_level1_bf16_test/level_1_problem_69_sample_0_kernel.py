import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose2d kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, const float* weight, const float* bias, float* output, 
                                        int batch_size, int in_channels, int height_in, int width_in,
                                        int out_channels, int kernel_h, int kernel_w,
                                        int stride_h, int stride_w, int pad_h, int pad_w,
                                        int dilation_h, int dilation_w, int output_padding_h, int output_padding_w) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height_out * width_out) return;

    int n = idx / (out_channels * height_out * width_out);
    int remaining = idx % (out_channels * height_out * width_out);
    int c_out = remaining / (height_out * width_out);
    remaining %= (height_out * width_out);
    int h_out = remaining / width_out;
    int w_out = remaining % width_out;

    int c_in = c_out % groups;
    int c_out_group = c_out / groups;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_start = h_out * stride_h - kh * dilation_h - pad_h;
        if (h_start < 0) h_start = 0;
        if (h_start >= height_in) break;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_start = w_out * stride_w - kw * dilation_w - pad_w;
            if (w_start < 0) w_start = 0;
            if (w_start >= width_in) break;

            int input_h = h_start + kh * dilation_h;
            int input_w = w_start + kw * dilation_w;

            if (input_h >= height_in || input_w >= width_in) continue;

            int input_idx = n * in_channels * height_in * width_in +
                            c_in * height_in * width_in +
                            input_h * width_in +
                            input_w;

            sum += input[input_idx] * weight[c_out_group * in_channels * kernel_h * kernel_w +
                                             c_in * kernel_h * kernel_w +
                                             kh * kernel_w +
                                             kw];
        }
    }

    sum += bias[c_out_group * groups + c_out % groups];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kernel_h, int kernel_w,
                                    int stride_h, int stride_w,
                                    int pad_h, int pad_w,
                                    int output_padding_h, int output_padding_w,
                                    int groups) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int out_channels = weight.size(0);
    int stride_h = stride_h;
    int stride_w = stride_w;
    int dilation_h = 1;
    int dilation_w = 1;

    int height_out = ((height_in - 1) * stride_h - 2 * pad_h + kernel_h + output_padding_h) / stride_h + 1;
    int width_out = ((width_in - 1) * stride_w - 2 * pad_w + kernel_w + output_padding_w) / stride_w + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * out_channels * height_out * width_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, height_in, width_in,
        out_channels, kernel_h, kernel_w,
        stride_h, stride_w, pad_h, pad_w,
        dilation_h, dilation_w, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    int kernel_h, int kernel_w,
                                    int stride_h, int stride_w,
                                    int pad_h, int pad_w,
                                    int output_padding_h, int output_padding_w,
                                    int groups);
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
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        pad_h, pad_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        groups = self.conv_transpose2d.groups
        
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x, 
            self.conv_transpose2d.weight, 
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0),
            kernel_h, kernel_w,
            stride_h, stride_w,
            pad_h, pad_w,
            output_padding_h, output_padding_w,
            groups
        )