import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d operation
source = """
#include <torch/extension.h>

__global__ void fused_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (output_h * output_w);
    int remaining = idx % (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    // Calculate input window start positions
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    // Check window bounds
    if (h_in_start < 0 || h_in_start + kernel_h > input_h || w_in_start < 0 || w_in_start + kernel_w > input_w) {
        output[idx] = 0.0f;
        return;
    }

    // Compute convolution sum
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int h_in = h_in_start + kh * dilation_h;
        for (int kw = 0; kw < kernel_w; ++kw) {
            int w_in = w_in_start + kw * dilation_w;
            int in_index = n * in_channels * input_h * input_w + 
                          kh * dilation_h * in_channels * input_w + 
                          kw * dilation_w * in_channels + 
                          in_channel;
            sum += input[in_index] * weight[kernel_index];
        }
    }
    output[idx] = sum;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> kernel_size,
                          std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation) {
    int kernel_h = kernel_size[0], kernel_w = kernel_size[1];
    int stride_h = stride.empty() ? 1 : stride[0];
    int stride_w = stride.empty() ? 1 : stride[1];
    int padding_h = padding.empty() ? 0 : padding[0];
    int padding_w = padding.empty() ? 0 : padding[1];
    int dilation_h = dilation.empty() ? 1 : dilation[0];
    int dilation_w = dilation.empty() ? 1 : dilation[1];

    auto input_s = input.sizes();
    auto weight_s = weight.sizes();
    int in_channels = input_s[1];
    int out_channels = weight_s[0];
    int input_h = input_s[2];
    int input_w = input_s[3];

    int output_h = (input_h + 2 * padding_h - dilation_h * (kernel_h - 1) - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - dilation_w * (kernel_w - 1) - kernel_w) / stride_w + 1;

    auto output = torch::empty({input_s[0], out_channels, output_h, output_w}, input.options());

    int num_elements = output.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        in_channels, out_channels,
        input_h, input_w,
        output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> kernel_size,
                          std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation);
"""

# Load the CUDA extension
conv_cuda = load_inline(
    name='conv_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_cuda.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.kernel_size,
            self.conv2d.stride,
            self.conv2d.padding,
            self.conv2d.dilation
        )