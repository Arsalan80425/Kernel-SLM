import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused depthwise and pointwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_pointwise_conv_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_h,
    int input_w,
    int kernel_h,
    int kernel_w,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * input_h * input_w) {
        return;
    }

    // Calculate output indices
    int batch = idx / (out_channels * input_h * input_w);
    int remaining = idx % (out_channels * input_h * input_w);
    int out_channel = remaining / (input_h * input_w);
    remaining %= (input_h * input_w);
    int i = remaining / input_w;
    int j = remaining % input_w;

    // Compute depthwise convolution sum
    float sum = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        int input_start_h = i - padding;
        int input_start_w = j - padding;
        for (int dh = 0; dh < kernel_h; ++dh) {
            int input_h_idx = input_start_h + dh * dilation;
            if (input_h_idx < 0 || input_h_idx >= input_h) continue;
            for (int dw = 0; dw < kernel_w; ++dw) {
                int input_w_idx = input_start_w + dw * dilation;
                if (input_w_idx < 0 || input_w_idx >= input_w) continue;
                
                int input_offset = batch * in_channels * input_h * input_w +
                                   c * input_h * input_w +
                                   input_h_idx * input_w +
                                   input_w_idx;
                
                int weight_offset = c * kernel_h * kernel_w +
                                    dh * kernel_w +
                                    dw;
                
                sum += input[input_offset] * depthwise_weights[weight_offset];
            }
        }
    }

    // Apply pointwise kernel
    int pointwise_offset = out_channel * in_channels;
    output[idx] = sum * pointwise_weights[pointwise_offset];
}

torch::Tensor fused_depthwise_pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = pointwise_weights.size(0);

    // Calculate output dimensions
    int kernel_h = depthwise_weights.size(2);
    int kernel_w = depthwise_weights.size(3);
    int stride = 1;
    int padding = 0;
    int dilation = 1;

    int output_h = (input_h + 2 * padding - dilation * (kernel_h - 1)) / stride + 1;
    int output_w = (input_w + 2 * padding - dilation * (kernel_w - 1)) / stride + 1;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());

    // Launch kernel
    int total_elements = batch_size * out_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_pointwise_conv_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        depthwise_weights.const_data_ptr<float>(),
        pointwise_weights.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_conv_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights
);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_conv_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_depthwise_pointwise_conv_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight
        )