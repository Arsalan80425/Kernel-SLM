import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution transpose, min, sum, GELU, and bias addition
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void fused_conv_min_sum_gelu_bias_kernel(
    const float* input, int input_batch, int input_channels, int input_height, int input_width,
    const float* weight, int weight_channels, int weight_kernel_h, int weight_kernel_w,
    const float* bias, int bias_shape,
    float* output, int output_batch, int output_channels, int output_height, int output_width,
    int stride_h, int stride_w, int kernel_h, int kernel_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_batch * output_height * output_width) return;

    int batch = idx / (output_height * output_width);
    int remainder = idx % (output_height * output_width);
    int height = remainder / output_width;
    int width = remainder % output_width;

    float min_val = INFINITY;

    for (int c_in = 0; c_in < input_channels; ++c_in) {
        int start_h = height * stride_h - kernel_h / 2;
        int start_w = width * stride_w - kernel_w / 2;

        for (int h = 0; h < kernel_h; ++h) {
            int in_h = start_h + h;
            if (in_h < 0 || in_h >= input_height) continue;
            for (int w = 0; w < kernel_w; ++w) {
                int in_w = start_w + w;
                if (in_w < 0 || in_w >= input_width) continue;
                int input_idx = batch * input_channels * input_height * input_width +
                                c_in * input_height * input_width +
                                in_h * input_width +
                                in_w;
                min_val = fminf(min_val, input[input_idx]);
            }
        }
    }

    float sum_val = 0.0f;
    for (int c_in = 0; c_in < input_channels; ++c_in) {
        int start_h = height * stride_h - kernel_h / 2;
        int start_w = width * stride_w - kernel_w / 2;

        for (int h = 0; h < kernel_h; ++h) {
            int in_h = start_h + h;
            if (in_h < 0 || in_h >= input_height) continue;
            for (int w = 0; w < kernel_w; ++w) {
                int in_w = start_w + w;
                if (in_w < 0 || in_w >= input_width) continue;
                int input_idx = batch * input_channels * input_height * input_width +
                                c_in * input_height * input_width +
                                in_h * input_width +
                                in_w;
                sum_val += input[input_idx];
            }
        }
    }

    float gelu = 0.5f * sum_val * (1.0f + tanhf(0.7978845608f * (sum_val + 0.044715f * sum_val * sum_val * sum_val)));

    int output_idx = batch * output_channels * output_height * output_width +
                     0 * output_height * output_width +
                     height * output_width +
                     width;
    output[output_idx] = gelu + bias[0];
}

torch::Tensor fused_conv_min_sum_gelu_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int kernel_h,
    int kernel_w
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_batch = input_batch;
    int output_channels = 1;
    int output_height = (input_height + stride_h - 1) / stride_h;
    int output_width = (input_width + stride_w - 1) / stride_w;

    auto output = torch::empty({output_batch, output_channels, output_height, output_width}, input.options());

    int num_elements = output_batch * output_height * output_width;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_min_sum_gelu_bias_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        input_batch, input_channels, input_height, input_width,
        weight.const_data_ptr<float>(), weight.size(0), kernel_h, kernel_w,
        bias.const_data_ptr<float>(), bias.size(0),
        output.data_ptr<float>(), output_batch, output_channels, output_height, output_width,
        stride_h, stride_w, kernel_h, kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_sum_gelu_bias_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h,
    int stride_w,
    int kernel_h,
    int kernel_w
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_sum_gelu_bias_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_conv_min_sum_gelu_bias_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1]
        )