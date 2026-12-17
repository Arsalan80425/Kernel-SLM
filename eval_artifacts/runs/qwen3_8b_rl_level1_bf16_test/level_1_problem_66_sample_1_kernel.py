```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Conv3d
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int batch_size,
    int group_size,
    int input_stride_d, int input_stride_h, int input_stride_w,
    int output_stride_d, int output_stride_h, int output_stride_w,
    int weight_stride_d, int weight_stride_h, int weight_stride_w,
    int weight_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) {
        return;
    }

    // Calculate output indices
    int b = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int c_out = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input window start indices
    int d_start = d_out * stride_d - padding_d;
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;

    // Apply dilation
    d_start += (dilation_d - 1) * (d_out * stride_d - padding_d) / stride_d;
    h_start += (dilation_h - 1) * (h_out * stride_h - padding_h) / stride_h;
    w_start += (dilation_w - 1) * (w_out * stride_w - padding_w) / stride_w;

    // Check if window is within input bounds
    if (d_start < 0 || d_start + kernel_d > input_depth || h_start < 0 || h_start + kernel_h > input_height || w_start < 0 || w_start + kernel_w > input_width) {
        return;
    }

    // Calculate sum
    float sum = 0.0f;
    for (int i = 0; i < kernel_d; ++i) {
        for (int j = 0; j < kernel_h; ++j) {
            for (int k = 0; k < kernel_w; ++k) {
                int input_idx = b * input_channels * input_stride_d * input_stride_h * input_stride_w +
                                c_in * input_stride_d * input_stride_h * input_stride_w +
                                (d_start + i) * input_stride_h * input_stride_w +
                                (h_start + j) * input_stride_w +
                                (w_start + k);
                sum += input[input_idx] * weight[weight_offset + i * kernel_h * kernel_w + j * kernel_w + k];
            }
        }
    }

    // Write output
    int output_idx = b * output_channels * output_stride_d * output_stride_h * output_stride_w +
                     c_out * output_stride_d * output_stride_h * output_stride_w +
                     d_out * output_stride_h * output_stride_w +
                     h_out * output_stride_w +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> dilation,
    int64_t groups
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int kernel_d = kernel_size[0];
    int kernel_h = kernel_size[1];
    int kernel_w = kernel_size[2];
    int stride_d = stride[0];
    int stride_h = stride[1];
    int stride_w = stride[2];
    int padding_d = padding[0];
    int padding_h = padding[1];
    int padding_w = padding[2];
    int dilation_d = dilation[0];
    int dilation_h = dilation[1];
    int dilation_w = dilation[2];
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);
    int output_depth = (input_depth + 2 * padding_d - dilation_d * (kernel_d - 1) - 1) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = batch_size * output_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    // Calculate input and weight strides
    int input_stride_d = input.stride(2);
    int input_stride_h = input.stride(3);
    int input_stride_w = input.stride(4);

    int weight_stride_d = weight.stride(3);
    int weight_stride_h = weight.stride(4);
    int weight_stride_w = weight.stride(5);

    // Calculate weight offset
    int weight_offset = 0;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        batch_size,
        groups,
        input_stride_d, input_stride_h, input_stride_w,
        output.stride(2), output.stride(3), output.stride(4),
        weight_stride_d, weight_stride_h, weight_stride_w,
        weight_offset
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, torch::Tensor weight, std::vector<int64_t> kernel_size, std::vector<int64_t> stride, std::vector<int64_t> padding, std::vector<int64_t> dilation, int64_t groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple