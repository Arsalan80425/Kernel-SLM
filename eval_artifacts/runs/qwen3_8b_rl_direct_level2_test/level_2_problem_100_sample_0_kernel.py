import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + clamp + divide
source = """
#include <torch/extension.h>

__global__ void conv_transpose_clamp_divide_kernel(
    const float* input,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width,
    int kernel_size,
    int stride,
    int padding,
    int output_channels,
    float min_value,
    float divisor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_depth * output_height * output_width) return;

    // Calculate output indices
    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d = (idx / (output_height * output_width)) % output_depth;
    int h = (idx / output_width) % output_height;
    int w = idx % output_width;

    // Calculate input indices
    int input_d_start = d * stride - padding;
    int input_h_start = h * stride - padding;
    int input_w_start = w * stride - padding;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int input_d = input_d_start + kd;
                int input_h = input_h_start + kh;
                int input_w = input_w_start + kw;

                if (input_d >= 0 && input_d < input_depth &&
                    input_h >= 0 && input_h < input_height &&
                    input_w >= 0 && input_w < input_width) {
                    int input_idx = n * input_channels * input_depth * input_height * input_width +
                                    c * input_depth * input_height * input_width +
                                    input_d * input_height * input_width +
                                    input_h * input_width +
                                    input_w;
                    float val = input[input_idx];
                    max_val = fmaxf(max_val, val);
                }
            }
        }
    }

    float result = max_val / divisor;
    result = fmaxf(result, min_value);
    output[idx] = result;
}

torch::Tensor conv_transpose_clamp_divide_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_channels,
    float min_value,
    float divisor
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = input_batch * output_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_clamp_divide_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width,
        kernel_size,
        stride,
        padding,
        output_channels,
        min_value,
        divisor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_clamp_divide_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_channels, float min_value, float divisor);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_clamp_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor

    def forward(self, x):
        return conv_ext.conv_transpose_clamp_divide_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.conv_transpose.out_channels,
            self.min_value,
            self.divisor
        )