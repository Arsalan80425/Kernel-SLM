import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for depthwise convolution
source = """
#include <torch/extension.h>

__global__ void depthwise_conv_kernel(const float* input, const float* weight, const float* bias,
                                     float* output, int in_channels, int out_channels,
                                     int kernel_size, int stride, int padding,
                                     int H_in, int W_in, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output->numel()) return;

    int batch = idx / (out_channels * H_out * W_out);
    int remaining = idx % (out_channels * H_out * W_out);
    int channel = remaining / (H_out * W_out);
    remaining = remaining % (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_in_start + i;
            int w_in = w_in_start + j;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = batch * in_channels * H_in * W_in +
                                channel * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx] * weight[i * kernel_size + j];
            }
        }
    }

    if (bias) {
        sum += bias[channel];
    }

    int output_idx = batch * out_channels * H_out * W_out +
                     channel * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int stride, int padding) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int kernel_size = weight.size(0);
    int out_channels = in_channels;

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = batch_size * out_channels * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        H_in,
        W_in,
        H_out,
        W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int stride, int padding);
"""

# Load the CUDA extension
depthwise_conv = load_inline(
    name='depthwise_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), 
                               stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        bias = self.conv2d.bias
        return depthwise_conv.depthwise_conv_cuda(x, weight, bias, self.conv2d.stride[0], self.conv2d.padding[0])