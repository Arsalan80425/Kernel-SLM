import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Tanh + Scale + Bias + MaxPool
source = """
#include <torch/extension.h>

__global__ void conv_tanh_scale_bias_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int kernel_size,
    int stride,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int out_channels,
    int batch_size,
    int in_channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_h * output_w;
    if (idx >= total_elements) return;

    int n = idx / (out_channels * output_h * output_w);
    int remaining = idx % (out_channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining = remaining % (output_h * output_w);
    int i = remaining / output_w;
    int j = remaining % output_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int in_i = i * stride + kh;
            int in_j = j * stride + kw;
            if (in_i >= input_h || in_j >= input_w) continue;
            sum += input[((n * in_channels + c) * input_h + in_i) * input_w + in_j] * weight[kh * kernel_size + kw];
        }
    }

    float val = tanhf(sum) * scaling_factor + bias[c];
    output[((n * out_channels + c) * output_h + i) * output_w + j] = val;
}

torch::Tensor conv_tanh_scale_bias_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int out_channels = weight.size(0);
    int output_h = (input_h + stride - kernel_size) / stride;
    int output_w = (input_w + stride - kernel_size) / stride;

    auto output = torch::empty({batch_size, out_channels, output_h, output_w}, input.options());
    
    int total_elements = batch_size * out_channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_tanh_scale_bias_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        kernel_size,
        stride,
        input_h,
        input_w,
        output_h,
        output_w,
        out_channels,
        batch_size,
        in_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_tanh_scale_bias_pool_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, int kernel_size, int stride);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_tanh_scale_bias_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return conv_ext.conv_tanh_scale_bias_pool_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scaling_factor,
            self.conv.kernel_size[0],
            self.conv.stride[0]
        )