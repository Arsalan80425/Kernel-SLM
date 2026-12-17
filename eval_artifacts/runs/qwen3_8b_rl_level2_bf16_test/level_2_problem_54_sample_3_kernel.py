import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, multiplication, LeakyReLU, and GELU
source = """
#include <torch/extension.h>

__global__ void fused_conv_leaky_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* multiplier,
    float* output,
    int stride_n,
    int stride_c,
    int stride_h,
    int stride_w,
    int kernel_h,
    int kernel_w,
    int stride_h_conv,
    int stride_w_conv,
    int padding_h,
    int padding_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int channels,
    int kernel_size_h,
    int kernel_size_w,
    int stride_h_conv,
    int stride_w_conv,
    int padding_h,
    int padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (channels * output_h * output_w);
    int remaining = idx % (channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int oh = remaining / output_w;
    int ow = remaining % output_w;

    // Calculate input window start positions
    int ih_start = oh * stride_h_conv - padding_h;
    int iw_start = ow * stride_w_conv - padding_w;

    // Apply convolution
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int ih = ih_start + kh;
            int iw = iw_start + kw;
            if (ih >= 0 && ih < input_h && iw >= 0 && iw < input_w) {
                int input_idx = n * stride_n + c * stride_c + ih * stride_h + iw * stride_w;
                sum += input[input_idx] * weight[kh * kernel_w + kw];
            }
        }
    }
    sum += bias[c];

    // Apply fused operations
    float x = sum * multiplier[c];
    float leaky = x > 0.0f ? x : 0.01f * x;
    float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));

    output[idx] = gelu;
}

torch::Tensor fused_conv_leaky_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor multiplier
) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int kernel_size_h = weight.size(2);
    int kernel_size_w = weight.size(3);
    int output_h = (input_h + 2 * padding_h - kernel_size_h) / stride_h_conv + 1;
    int output_w = (input_w + 2 * padding_w - kernel_size_w) / stride_w_conv + 1;

    torch::Tensor output = torch::empty({batch_size, channels, output_h, output_w}, input.options());

    int total_elements = batch_size * channels * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_leaky_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        multiplier.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.stride(0),
        input.stride(1),
        input.stride(2),
        input.stride(3),
        kernel_size_h,
        kernel_size_w,
        stride_h_conv,
        stride_w_conv,
        padding_h,
        padding_w,
        input_h,
        input_w,
        output_h,
        output_w,
        channels,
        kernel_size_h,
        kernel_size_w,
        stride_h_conv,
        stride_w_conv,
        padding_h,
        padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_leaky_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor multiplier);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_leaky_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()

    def forward(self, x):
        return fused_ops.fused_conv_leaky_gelu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.multiplier
        )