import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + LeakyReLU + GELU
source = """
#include <torch/extension.h>

__global__ void fused_conv_leaky_gelu_kernel(
    const float* input, const float* weight, const float* bias,
    const float* multiplier, float* output,
    int input_channels, int output_channels, int height, int width,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int padding_h, int padding_w, int dilation_h, int dilation_w,
    float negative_slope, float multiplier_shape_h, float multiplier_shape_w,
    int num_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate spatial coordinates
    int spatial_idx = idx / output_channels;
    int c_out = idx % output_channels;
    int h_out = spatial_idx / width;
    int w_out = spatial_idx % width;

    // Calculate input window start positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_start + kh * dilation_h;
            int w_in = w_start + kw * dilation_w;
            if (h_in >= 0 && h_in < height && w_in >= 0 && w_in < width) {
                int input_idx = (c_out * input_channels + h_in * width + w_in) * output_channels;
                sum += input[input_idx];
            }
        }
    }

    // Apply bias and multiplier
    sum += bias[c_out];
    sum *= multiplier[c_out];

    // Apply LeakyReLU and GELU
    float leaky = sum > 0 ? sum : sum * negative_slope;
    float gelu = 0.5f * leaky * (1.0f + tanhf(0.7978845608f * (leaky + 0.044715f * leaky * leaky * leaky)));

    output[idx] = gelu;
}

torch::Tensor fused_conv_leaky_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor multiplier, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, float negative_slope
) {
    // Get input dimensions
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    // Calculate output dimensions
    int output_height = (height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_width = (width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;
    int output_channels = weight.size(0);

    // Create output tensor
    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());

    // Calculate total elements
    int num_elements = output.numel();

    // Launch kernel
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_leaky_gelu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        height,
        width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        negative_slope,
        multiplier.size(0),
        multiplier.size(1),
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_leaky_gelu_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor multiplier, int kernel_h, int kernel_w,
    int stride_h, int stride_w, int padding_h, int padding_w,
    int dilation_h, int dilation_w, float negative_slope
);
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
            self.multiplier,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1],
            self.conv.dilation[0],
            self.conv.dilation[1],
            self.leaky_relu.negative_slope
        )