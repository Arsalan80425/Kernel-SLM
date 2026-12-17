import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused conv + tanh + scale + bias + maxpool
source = """
#include <torch/extension.h>

__global__ void fused_conv_act_scale_bias_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int input_size,
    int input_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int output_channels,
    int output_height,
    int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_channels * output_height * output_width) return;

    int c_out = idx / (output_height * output_width);
    int remainder = idx % (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_out * stride + i;
            int w_in = w_out * stride + j;
            if (h_in >= input_height || w_in >= input_width) continue;

            int input_idx = ((c_out * input_height + h_in) * input_width + w_in) * input_channels;
            float val = input[input_idx + c_out];
            val = tanhf(val) * scaling_factor + bias[c_out];
            max_val = fmaxf(max_val, val);
        }
    }
    output[idx] = max_val;
}

torch::Tensor fused_conv_act_scale_bias_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding
) {
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);
    int output_channels = weight.size(0);
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input.size(0), output_channels, output_height, output_width}, input.options());
    int total_elements = output_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_act_scale_bias_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scaling_factor,
        output.data_ptr<float>(),
        input.numel(),
        input_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        output_channels,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_act_scale_bias_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_act_scale_bias_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.pool_kernel_size = pool_kernel_size
        self.stride = 2
        self.padding = 0

    def forward(self, x):
        return fused_ops.fused_conv_act_scale_bias_pool_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.scaling_factor,
            self.pool_kernel_size,
            self.stride,
            self.padding
        )