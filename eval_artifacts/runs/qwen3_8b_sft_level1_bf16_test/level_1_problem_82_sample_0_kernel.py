import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise convolution with optional bias
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_conv_kernel(
    const float* input, 
    const float* bias, 
    float* output, 
    int batch_size, 
    int in_channels, 
    int height_in, 
    int width_in, 
    int kernel_size, 
    int stride, 
    int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int output_h = idx / width_in;
    int output_w = idx % width_in;

    if (output_h >= height_in || output_w >= width_in) return;

    for (int b = 0; b < batch_size; ++b) {
        for (int c = 0; c < in_channels; ++c) {
            float sum = 0.0f;
            for (int i = 0; i < kernel_size; ++i) {
                for (int j = 0; j < kernel_size; ++j) {
                    int input_h = output_h + i - padding;
                    int input_w = output_w + j - padding;
                    if (input_h >= 0 && input_h < height_in && input_w >= 0 && input_w < width_in) {
                        sum += input[b * in_channels * height_in * width_in + c * height_in * width_in + input_h * width_in + input_w];
                    }
                }
            }
            if (bias) {
                sum += bias[c];
            }
            output[b * in_channels * height_in * width_in + c * height_in * width_in + output_h * width_in + output_w] = sum;
        }
    }
}

torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input, 
    torch::Tensor bias, 
    int kernel_size, 
    int stride, 
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int height_out = (height_in + 2 * padding - kernel_size) / stride + 1;
    int width_out = (width_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, in_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * height_out * width_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_conv_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        height_in,
        width_in,
        kernel_size,
        stride,
        padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_conv_cuda(
    torch::Tensor input, 
    torch::Tensor bias, 
    int kernel_size, 
    int stride, 
    int padding
);
"""

# Load the CUDA extension
depthwise_conv_extension = load_inline(
    name='depthwise_conv_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_conv_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv2d.kernel_size[0]
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        bias = self.conv2d.bias if self.conv2d.bias is not None else None
        return depthwise_conv_extension.fused_depthwise_conv_cuda(x, bias, kernel_size, stride, padding)