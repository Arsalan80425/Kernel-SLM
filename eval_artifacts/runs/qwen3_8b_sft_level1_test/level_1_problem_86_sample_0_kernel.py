import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise + pointwise convolution
source = """
#include <torch/extension.h>

__global__ void fused_depthwise_pointwise_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    const float* depthwise_bias,
    const float* pointwise_bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int height_in,
    int width_in,
    int height_out,
    int width_out
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= batch_size * out_channels * height_out * width_out) return;

    // Decompose output index into (n, c_out, h_out, w_out)
    int n = output_idx / (out_channels * height_out * width_out);
    int rem = output_idx % (out_channels * height_out * width_out);
    int c_out = rem / (height_out * width_out);
    rem %= height_out * width_out;
    int h_out = rem / width_out;
    int w_out = rem % width_out;

    // Calculate input window start positions
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Initialize sum
    float sum = 0.0f;

    // Apply depthwise convolution (with bias)
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        float bias = depthwise_bias[c_in];
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int h_in = h_in_start + i * dilation;
                int w_in = w_in_start + j * dilation;
                if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                    sum += input[n * in_channels * height_in * width_in + c_in * height_in * width_in + h_in * width_in + w_in] 
                           * depthwise_weights[c_in * kernel_size * kernel_size + i * kernel_size + j] + bias;
                }
            }
        }
    }

    // Apply pointwise convolution (with bias)
    sum = sum * pointwise_weights[c_out] + (pointwise_bias ? pointwise_bias[c_out] : 0.0f);
    output[output_idx] = sum;
}

torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int height_out = (height_in + 2 * padding - dilation * (kernel_size - 1) - stride) / stride + 1;
    int width_out = (width_in + 2 * padding - dilation * (kernel_size - 1) - stride) / stride + 1;
    auto output = torch::empty({batch_size, pointwise_weights.size(0), height_out, width_out}, input.options());

    int total_elements = batch_size * pointwise_weights.size(0) * height_out * width_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_depthwise_pointwise_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        depthwise_weights.const_data_ptr<float>(),
        pointwise_weights.const_data_ptr<float>(),
        depthwise_bias.const_data_ptr<float>(),
        pointwise_bias.const_data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        pointwise_weights.size(0),
        kernel_size,
        stride,
        padding,
        dilation,
        height_in,
        width_in,
        height_out,
        width_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_depthwise_pointwise_cuda(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor depthwise_bias,
    torch::Tensor pointwise_bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_depthwise_pointwise_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.fused_depthwise_pointwise_cuda(
            x,
            self.depthwise.weight,
            self.pointwise.weight,
            self.depthwise.bias,
            self.pointwise.bias,
            self.depthwise.kernel_size[0],
            self.depthwise.stride[0],
            self.depthwise.padding[0],
            self.depthwise.dilation[0]
        )