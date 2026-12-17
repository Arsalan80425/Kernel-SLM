import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused depthwise convolution CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_conv_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int H_in,
    int W_in,
    int H_out,
    int W_out
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * H_out * W_out * out_channels) return;

    // Calculate output indices
    int b = index / (H_out * W_out * out_channels);
    int remaining = index % (H_out * W_out * out_channels);
    int c_out = remaining / (H_out * W_out);
    int remaining2 = remaining % (H_out * W_out);
    int h_out = remaining2 / W_out;
    int w_out = remaining2 % W_out;

    // Calculate input window
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int h_in = h_start + kh;
                int w_in = w_start + kw;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = b * in_channels * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                    sum += input[input_idx] * weight[c_in * kernel_size * kernel_size + kh * kernel_size + kw];
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    int output_idx = b * out_channels * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding
) {
    int in_channels = input.size(1);
    int kernel_size = sqrt(weight.size(0));
    int out_channels = weight.size(0) / in_channels;
    
    int batch_size = input.size(0);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());
    
    int total_elements = batch_size * H_out * W_out * out_channels;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias ? bias.const_data_ptr<float>() : nullptr,
        batch_size,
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
torch::Tensor fused_depthwise_conv_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_conv_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.empty(0),
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )