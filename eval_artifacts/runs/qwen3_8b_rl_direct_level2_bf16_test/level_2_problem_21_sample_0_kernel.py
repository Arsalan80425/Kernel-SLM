import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Add + Mul + Sigmoid
source = """
#include <torch/extension.h>

__global__ void fused_conv_add_mul_sigmoid_kernel(
    const float* input, const float* weight, const float* bias, const float* scale,
    float* output, int num_elements, int kernel_size, int stride, int padding, int dilation,
    int input_channels, int output_channels, int height_out, int width_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (output_channels * height_out * width_out);
    int c_out = (idx / (height_out * width_out)) % output_channels;
    int h_out = (idx / width_out) % height_out;
    int w_out = idx % width_out;

    int h_in = h_out * stride - padding;
    int w_in = w_out * stride - padding;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int h_in_k = h_in + k * dilation;
        int w_in_k = w_in + k * dilation;
        if (h_in_k >= 0 && h_in_k < input_channels && w_in_k >= 0 && w_in_k < input_channels) {
            sum += input[n * input_channels * input_channels + c_out * input_channels * input_channels + h_in_k * input_channels + w_in_k];
        }
    }

    sum += bias[c_out];
    sum *= scale[c_out];
    sum = 1.0f / (1.0f + expf(-sum));
    output[idx] = sum;
}

torch::Tensor fused_conv_add_mul_sigmoid_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale,
    int kernel_size, int stride, int padding, int dilation
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int height_out = input.size(2) / stride;
    int width_out = input.size(3) / stride;

    auto output = torch::empty({input.size(0), output_channels, height_out, width_out}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_add_mul_sigmoid_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        kernel_size,
        stride,
        padding,
        dilation,
        input_channels,
        output_channels,
        height_out,
        width_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_add_mul_sigmoid_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale,
    int kernel_size, int stride, int padding, int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_add_mul_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return fused_ops.fused_conv_add_mul_sigmoid_cuda(
            x, self.conv.weight, self.bias, self.scale,
            self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0], self.conv.dilation[0]
        )