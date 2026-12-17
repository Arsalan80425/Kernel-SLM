import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 2D convolution
source = """
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output, 
                             int batch_size, int in_channels, int out_channels, 
                             int height, int width, int kernel_h, int kernel_w, 
                             int stride_h, int stride_w, int pad_h, int pad_w,
                             int dilation_h, int dilation_w, const float* bias) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height * width) return;

    int b = idx / (out_channels * height * width);
    int remaining = idx % (out_channels * height * width);
    int c_out = remaining / (height * width);
    remaining %= (height * width);
    int h_out = remaining / width;
    int w_out = remaining % width;

    int sum = 0;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_out * stride_h - pad_h + kh * dilation_h;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_out * stride_w - pad_w + kw * dilation_w;
                if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                    int input_idx = b * in_channels * height * width + c_in * height * width + h_in * width + w_in;
                    int weight_idx = c_in * kernel_h * kernel_w + kh * kernel_w + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }
    output[idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                          int kernel_h, int kernel_w, int stride_h, int stride_w,
                          int pad_h, int pad_w, int dilation_h, int dilation_w) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int out_channels = weight.size(0);
    int output_h = (height + 2 * pad_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int output_w = (width + 2 * pad_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());
    
    int total_elements = batch_size * out_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size, in_channels, out_channels, height, width, kernel_h, kernel_w,
        stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w,
        bias ? bias.const_data_ptr<float>() : nullptr
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                          int kernel_h, int kernel_w, int stride_h, int stride_w,
                          int pad_h, int pad_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv2d_extension = load_inline(
    name='conv2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_h, self.kernel_w = kernel_size
        self.stride_h, self.stride_w = stride, stride
        self.pad_h, self.pad_w = padding
        self.dilation_h, self.dilation_w = dilation
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_extension.conv2d_cuda(
            x,
            self.weight,
            self.bias if self.bias else torch.tensor([]),
            self.kernel_h,
            self.kernel_w,
            self.stride_h,
            self.stride_w,
            self.pad_h,
            self.pad_w,
            self.dilation_h,
            self.dilation_w
        )