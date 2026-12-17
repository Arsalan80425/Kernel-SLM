import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose, bias subtraction, and tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_bias_tanh_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int H_in,
    int W_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int H_out,
    int W_out,
    int kernel_area
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (out_channels * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % out_channels;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    float sum = 0.0f;

    // Calculate input window dimensions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Iterate over kernel window
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_start + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int c_in = (h_in * W_in + w_in) % in_channels;
                int input_idx = n * in_channels * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                sum += val * weight[c_in * kernel_area + kh * kernel_size + kw];
            }
        }
    }

    // Apply bias and tanh
    float val = sum - bias[c_out];
    output[idx] = tanhf(val);
}

torch::Tensor fused_conv_transpose_bias_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int kernel_size
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (batch_size, in_channels, H_in, W_in)");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D (in_channels, kernel_size, kernel_size, out_channels)");
    TORCH_CHECK(bias.dim() == 3, "Bias must be 3D (out_channels, 1, 1)");

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int out_channels = weight.size(3);
    int kernel_area = kernel_size * kernel_size;

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding - output_padding) / stride + output_padding;
    int W_out = (W_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose_bias_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.contiguous().const_data_ptr<float>(),
        bias.contiguous().const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H_in,
        W_in,
        kernel_size,
        stride,
        padding,
        output_padding,
        H_out,
        W_out,
        kernel_area
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose_bias_tanh_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int kernel_size
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose_bias_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_transpose_bias_tanh_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.kernel_size[0]
        )