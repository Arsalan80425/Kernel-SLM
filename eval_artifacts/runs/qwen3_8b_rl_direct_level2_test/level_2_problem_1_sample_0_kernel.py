import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose + ReLU + Add CUDA kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose_relu_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * output_height * output_width) return;

    // Calculate output indices
    int b = idx / (out_channels * output_height * output_width);
    int remaining = idx % (out_channels * output_height * output_width);
    int c = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h = remaining / output_width;
    int w = remaining % output_width;

    // Calculate input window
    int start_h = h * stride - padding;
    int start_w = w * stride - padding;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = start_h + kh;
            int input_w = start_w + kw;
            if (input_h >= 0 && input_h < input_height && input_w >= 0 && input_w < input_width) {
                int input_idx = b * in_channels * input_height * input_width +
                                c * input_height * input_width +
                                input_h * input_width +
                                input_w;
                sum += input[input_idx] * weight[kh * kernel_size + kw];
            }
        }
    }

    // Apply ReLU and add bias
    sum = fmaxf(sum, 0.0f) + bias[c];
    output[idx] = sum;
}

torch::Tensor conv_transpose_relu_add_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, output_height, output_width}, input.options());

    int total_elements = batch_size * out_channels * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_add_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_add_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_add_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return conv_ext.conv_transpose_relu_add_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.stride,
            self.conv.padding
        )