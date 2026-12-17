import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int output_channels,
    int output_depth,
    int output_height,
    int output_width,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= output_channels * output_depth * output_height * output_width) return;

    // Decompose index into output dimensions
    int c_out = idx / (output_depth * output_height * output_width);
    int remaining = idx % (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    // Calculate input window start positions
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Apply dilation
    d_start += (dilation - 1) * (kernel_size - 1);
    h_start += (dilation - 1) * (kernel_size - 1);
    w_start += (dilation - 1) * (kernel_size - 1);

    // Clamp input window to valid range
    d_start = max(0, min(d_start, input_depth - 1));
    h_start = max(0, min(h_start, input_height - 1));
    w_start = max(0, min(w_start, input_width - 1));

    float sum = 0.0f;

    // Iterate over kernel window
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                if (d_in >= 0 && d_in < input_depth && h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                    int input_idx = blockIdx.y * blockDim.y + threadIdx.y;
                    int c_in = input_idx / (input_depth * input_height * input_width);
                    int d_in_idx = input_idx % (input_depth * input_height * input_width);
                    int h_in_idx = d_in_idx / input_width;
                    int w_in_idx = d_in_idx % input_width;

                    if (c_in < input_channels && d_in_idx < input_depth && h_in_idx < input_height && w_in_idx < input_width) {
                        sum += input[c_in * input_depth * input_height * input_width + d_in_idx * input_height * input_width + h_in_idx * input_width + w_in_idx];
                    }
                }
            }
        }
    }

    // Apply weight and bias
    int weight_idx = c_out * input_channels * kernel_size * kernel_size * kernel_size;
    for (int kd = 0; kd < kernel_size; ++kd) {
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                weight_idx += kd * kernel_size * kernel_size + kh * kernel_size + kw;
                sum += sum * weight[weight_idx];
            }
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride,
    int64_t padding,
    int64_t dilation,
    bool has_bias,
    torch::Tensor bias
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int kernel_size = weight.size(2);

    int output_depth = (input.size(2) - 1) * stride + kernel_size - 2 * padding;
    int output_height = (input.size(3) - 1) * stride + kernel_size - 2 * padding;
    int output_width = (input.size(4) - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({input.size(0), output_channels, output_depth, output_height, output_width}, input.options());

    int total_elements = output_channels * output_depth * output_height * output_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        input.size(2),
        input.size(3),
        input.size(4),
        kernel_size,
        stride,
        padding,
        dilation,
        output_channels,
        output_depth,
        output_height,
        output_width,
        has_bias,
        bias.const_data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int64_t stride,
    int64_t padding,
    int64_t dilation,
    bool has_bias,
    torch::Tensor bias
);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.dilation[0],
            self.conv_transpose3d.bias is not None,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0)
        )