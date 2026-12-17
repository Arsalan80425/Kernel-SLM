import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d with bias
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    const int input_channels,
    const int output_channels,
    const int kernel_size,
    const int stride,
    const int padding,
    const int output_padding,
    const int dilation,
    const bool has_bias,
    const float* bias,
    const int input_batch,
    const int input_depth,
    const int input_height,
    const int input_width,
    const int output_depth,
    const int output_height,
    const int output_width
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_output_elements = input_batch * output_channels * output_depth * output_height * output_width;
    if (idx >= total_output_elements) return;

    // Calculate output indices
    const int n = idx / (output_channels * output_depth * output_height * output_width);
    const int remainder = idx % (output_channels * output_depth * output_height * output_width);
    const int c_out = remainder / (output_depth * output_height * output_width);
    remainder %= (output_depth * output_height * output_width);
    const int d_out = remainder / (output_height * output_width);
    remainder %= (output_height * output_width);
    const int h_out = remainder / output_width;
    const int w_out = remainder % output_width;

    // Calculate input indices
    const int d_in_start = d_out * stride - padding;
    const int h_in_start = h_out * stride - padding;
    const int w_in_start = w_out * stride - padding;

    // Check input boundaries
    const int d_in_end = d_in_start + kernel_size * dilation;
    const int h_in_end = h_in_start + kernel_size * dilation;
    const int w_in_end = w_in_start + kernel_size * dilation;

    float sum = 0.0f;

    for (int kd = d_in_start; kd < d_in_end; kd += dilation) {
        for (int kh = h_in_start; kh < h_in_end; kh += dilation) {
            for (int kw = w_in_start; kw < w_in_end; kw += dilation) {
                const int d_in = kd;
                const int h_in = kh;
                const int w_in = kw;

                if (d_in >= 0 && d_in < input_depth && h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                    const int c_in = c_out / groups;
                    const int c_out_group = c_out % groups;

                    const int input_idx = n * input_channels * input_depth * input_height * input_width +
                                          c_in * input_depth * input_height * input_width +
                                          d_in * input_height * input_width +
                                          h_in * input_width +
                                          w_in;

                    const int weight_idx = c_out_group * input_channels * kernel_size * kernel_size * kernel_size +
                                          c_in * kernel_size * kernel_size * kernel_size +
                                          kd * kernel_size * kernel_size +
                                          kh * kernel_size +
                                          kw;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
    }

    const int output_idx = n * output_channels * output_depth * output_height * output_width +
                          c_out * output_depth * output_height * output_width +
                          d_out * output_height * output_width +
                          h_out * output_width +
                          w_out;

    output[output_idx] = sum + (has_bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups
) {
    const int input_channels = input.size(1);
    const int output_channels = weight.size(0);
    const int kernel_size = weight.size(2);
    const int input_batch = input.size(0);
    const int input_depth = input.size(2);
    const int input_height = input.size(3);
    const int input_width = input.size(4);

    const int output_depth = (input_depth + 2 * padding - output_padding) / stride + 1;
    const int output_height = (input_height + 2 * padding - output_padding) / stride + 1;
    const int output_width = (input_width + 2 * padding - output_padding) / stride + 1;

    const int total_output_elements = input_batch * output_channels * output_depth * output_height * output_width;
    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    const int block_size = 256;
    const int grid_size = (total_output_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        dilation,
        bias.defined(),
        bias.defined() ? bias.const_data_ptr<float>() : nullptr,
        input_batch,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding, int dilation, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, 
                                                  output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.groups
        )