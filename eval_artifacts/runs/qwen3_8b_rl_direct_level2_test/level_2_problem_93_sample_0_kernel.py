import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float add_value,
    float multiply_value,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_out,
    int width_out,
    int kernel_size,
    int stride,
    int input_height,
    int input_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * height_out * width_out) return;

    int b = idx / (out_channels * height_out * width_out);
    int remaining = idx % (out_channels * height_out * width_out);
    int c = remaining / (height_out * width_out);
    remaining %= (height_out * width_out);
    int h_out = remaining / width_out;
    int w_out = remaining % width_out;

    int start_h = h_out * stride - (kernel_size - 1) / 2;
    int start_w = w_out * stride - (kernel_size - 1) / 2;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = start_h + kh;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = start_w + kw;
            if (w_in < 0 || w_in >= input_width) continue;
            int input_idx = b * in_channels * input_height * input_width +
                            c * input_height * input_width +
                            h_in * input_width +
                            w_in;
            sum += input[input_idx];
        }
    }

    sum = sum / (kernel_size * kernel_size);
    sum += bias[c];
    sum = fminf(sum, 0.0f);
    sum = 0.5f * (sum + tanhf(0.7978845608f * sum));
    sum *= multiply_value;
    output[idx] = sum;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float add_value,
    float multiply_value,
    int kernel_size,
    int stride
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int out_channels = weight.size(0);
    int height_out = (input_height - 1) * stride + kernel_size;
    int width_out = (input_width - 1) * stride + kernel_size;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    int total_elements = batch_size * out_channels * height_out * width_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value,
        multiply_value,
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_out,
        width_out,
        kernel_size,
        stride,
        input_height,
        input_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float add_value, float multiply_value, int kernel_size, int stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.add_value,
            self.multiply_value,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0]
        )