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
    int num_elements,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int input_height,
    int input_width,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (output_channels * output_height * output_width);
    int remaining = idx % (output_channels * output_height * output_width);
    int c_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    float min_val = INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_in = h_out * stride - kh;
        if (h_in < 0 || h_in >= input_height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_in = w_out * stride - kw;
            if (w_in < 0 || w_in >= input_width) continue;
            int c_in = c_out;
            int input_idx = n * input_channels * input_height * input_width + c_in * input_height * input_width + h_in * input_width + w_in;
            float val = input[input_idx];
            val = val + add_value;
            val = fminf(val, 0.0f);
            val = 0.5f * (val + tanhf(0.7978845608f * val));
            val = val * multiply_value;
            min_val = fminf(min_val, val);
        }
    }
    output[idx] = min_val;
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
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_channels = weight.size(0);
    int output_height = (input_height - 1) * stride + kernel_size;
    int output_width = (input_width - 1) * stride + kernel_size;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width}, input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        add_value,
        multiply_value,
        output.mutable_data_ptr<float>(),
        num_elements,
        input_channels,
        output_channels,
        kernel_size,
        stride,
        input_height,
        input_width,
        output_height,
        output_width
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