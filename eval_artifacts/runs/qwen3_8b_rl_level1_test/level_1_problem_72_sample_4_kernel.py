```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w,
    int output_batch,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width,
    int groups,
    int channels_per_group,
    int input_stride_d,
    int input_stride_h,
    int input_stride_w,
    int output_stride_d,
    int output_stride_h,
    int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_batch * output_channels * output_depth * output_height * output_width) return;

    int n = idx / (output_channels * output_depth * output_height * output_width);
    int c_out = (idx / (output_depth * output_height * output_width)) % output_channels;
    int d_out = (idx / (output_height * output_width)) % output_depth;
    int h_out = (idx / output_width) % output_height;
    int w_out = idx % output_width;

    int g = c_out / channels_per_group;
    int c_in = g * channels_per_group + c_out % channels_per_group;

    int kernel_start_d = d_out * stride_d - output_padding_d;
    int kernel_start_h = h_out * stride_h - output_padding_h;
    int kernel_start_w = w_out * stride_w - output_padding_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = kernel_start_d + kd;
        if (input_d < 0 || input_d >= input_depth) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = kernel_start_h + kh;
            if (input_h < 0 || input_h >= input_height) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = kernel_start_w + kw;
                if (input_w < 0 || input_w >= input_width) continue;

                int input_idx = n * input_channels * input_stride_d * input_stride_h * input_stride_w +
                                c_in * input_stride_d * input_stride_h * input_stride_w +
                                input_d * input_stride_h * input_stride_w +
                                input_h * input_stride_w +
                                input_w;

                int weight_idx = g * channels_per_group * kernel_d * kernel_h * kernel_w +
                                 c_in * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum + (bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int kernel_d = kernel_size[0], kernel_h = kernel_size[1], kernel_w = kernel_size[2];
    int stride_d = stride[0], stride_h = stride[1], stride_w = stride[2];
    int output_padding_d = output_padding[0], output_padding_h = output_padding[1], output_padding_w = output_padding[2];

    int output_depth = (input_depth * stride_d - 2 * padding[0] + output_padding_d) / stride_d;
    int output_height = (input_height * stride_h - 2 * padding[1] + output_padding_h) / stride_h;
    int output_width = (input_width * stride_w - 2 * padding[2] + output_padding_w) / stride_w;

    int output_batch = input_batch;
    int output_channels = weight.size(0);
    int channels_per_group = input_channels / groups;

    auto output = torch::empty({output_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    int output_stride_d = output.stride(2);
    int output_stride_h = output.stride(3);
    int output_stride_w = output.stride(4);

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        output_padding_d, output_padding_h, output_padding_w,
        output_batch, output_channels, output_depth, output_height, output_width,
        groups, channels_per_group,
        input_stride_d, input_stride_h, input_stride_w,
        output_stride_d, output_stride_h, output_stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                    std::vector<int64_t> kernel_size, std::vector<int64_t> stride,
                                    std::vector<int64_t> padding, std::vector<int64_t> output_padding,
                                    int64_t groups);
"""

# Load the CUDA extension
conv_transpose3d_ext = load_inline(
    name='conv_transpose3d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0