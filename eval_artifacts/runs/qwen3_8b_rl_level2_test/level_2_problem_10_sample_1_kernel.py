import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose, maxpool, hardtanh, mean, and tanh
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose_maxpool_hardtanh_mean_tanh_kernel(
    const float* input, float* output,
    int input_channels, int input_height, int input_width,
    int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding,
    int maxpool_kernel_size, int maxpool_stride,
    float hardtanh_min, float hardtanh_max,
    int batch_size) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output = batch_size * output_channels * output_height * output_width;
    if (index >= total_output) return;

    // Calculate output indices
    int b = index / (output_channels * output_height * output_width);
    int remainder = index % (output_channels * output_height * output_width);
    int c = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    int h_out = remainder / output_width;
    int w_out = remainder % output_width;

    // Compute input indices for conv transpose
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;
    int h_in_end = h_in_start + kernel_size;
    int w_in_end = w_in_start + kernel_size;

    // Conv transpose computation
    float sum = 0.0f;
    for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
        for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                int input_idx = b * input_channels * input_height * input_width +
                                c * input_height * input_width +
                                h_in * input_width +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    // Max pooling
    float max_val = -INFINITY;
    for (int i = 0; i < maxpool_kernel_size; ++i) {
        for (int j = 0; j < maxpool_kernel_size; ++j) {
            int h_in = h_out * maxpool_stride + i;
            int w_in = w_out * maxpool_stride + j;
            if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                max_val = fmaxf(max_val, sum);
            }
        }
    }

    // Hardtanh
    float val = fminf(fmaxf(max_val, hardtanh_min), hardtanh_max);

    // Mean reduction
    float mean_val = val;

    // Final tanh
    output[index] = tanhf(mean_val);
}

torch::Tensor fused_ops_cuda(torch::Tensor input,
                             int kernel_size, int stride, int padding,
                             int maxpool_kernel_size, int maxpool_stride,
                             float hardtanh_min, float hardtanh_max) {

    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    // Calculate output dimensions
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    output_height = (output_height + maxpool_kernel_size - 1) / maxpool_stride;
    output_width = (output_width + maxpool_kernel_size - 1) / maxpool_stride;

    auto output = torch::empty({input.size(0), input_channels, output_height, output_width}, input.options());

    int total_output = input.size(0) * input_channels * output_height * output_width;
    const int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_hardtanh_mean_tanh_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels, input_height, input_width,
        input_channels, output_height, output_width,
        kernel_size, stride, padding,
        maxpool_kernel_size, maxpool_stride,
        hardtanh_min, hardtanh_max,
        input.size(0)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input,
                             int kernel_size, int stride, int padding,
                             int maxpool_kernel_size, int maxpool_stride,
                             float hardtanh_min, float hardtanh_max);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.maxpool.kernel_size[0],
            self.maxpool.stride[0],
            self.hardtanh.min_val,
            self.hardtanh.max_val
        )