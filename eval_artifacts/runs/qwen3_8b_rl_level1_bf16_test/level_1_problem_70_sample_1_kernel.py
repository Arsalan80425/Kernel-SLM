import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int dilation_depth, int dilation_height, int dilation_width,
    int groups,
    int batch_size,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_depth * output_height * output_width) return;

    // Decompose index into 5D coordinates
    int b = idx / (output_channels * output_depth * output_height * output_width);
    int rem = idx % (output_channels * output_depth * output_height * output_width);
    int c = rem / (output_depth * output_height * output_width);
    rem %= (output_depth * output_height * output_width);
    int d_out = rem / (output_height * output_width);
    rem %= (output_height * output_width);
    int h_out = rem / output_width;
    int w_out = rem % output_width;

    // Calculate input window start positions
    int d_in_start = d_out * stride_depth - padding_depth;
    int h_in_start = h_out * stride_height - padding_height;
    int w_in_start = w_out * stride_width - padding_width;

    // Check window boundaries
    if (d_in_start < 0 || d_in_start >= input_depth - dilation_depth * (kernel_depth - 1) || 
        h_in_start < 0 || h_in_start >= input_height - dilation_height * (kernel_height - 1) ||
        w_in_start < 0 || w_in_start >= input_width - dilation_width * (kernel_width - 1)) {
        output[idx] = 0.0f;
        return;
    }

    // Apply weight and bias
    float sum = 0.0f;
    int group_size = input_channels / groups;
    int c_in_start = c * group_size;
    int c_in_end = (c + 1) * group_size;

    for (int kd = 0; kd < kernel_depth; ++kd) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kw = 0; kw < kernel_width; ++kw) {
                int d_in = d_in_start + kd * dilation_depth;
                int h_in = h_in_start + kh * dilation_height;
                int w_in = w_in_start + kw * dilation_width;

                for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
                    int weight_idx = (c_in - c_in_start) + (d_in - d_in_start) * kernel_depth * groups + 
                                    (h_in - h_in_start) * kernel_height * groups + 
                                    (w_in - w_in_start) * kernel_width * groups + 
                                    c * group_size * kernel_depth * kernel_height * kernel_width;
                    sum += input[b * input_channels * input_depth * input_height * input_width + 
                               c_in * input_depth * input_height * input_width + 
                               d_in * input_height * input_width + 
                               h_in * input_width + 
                               w_in] * weight[weight_idx];
                }
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation
) {
    auto input_channels = input.size(1);
    auto output_channels = weight.size(0);
    auto kernel_depth = kernel_size;
    auto kernel_height = kernel_size;
    auto kernel_width = kernel_size;
    auto stride_depth = stride;
    auto stride_height = stride;
    auto stride_width = stride;
    auto padding_depth = padding;
    auto padding_height = padding;
    auto padding_width = padding;
    auto output_padding_depth = output_padding;
    auto output_padding_height = output_padding;
    auto output_padding_width = output_padding;
    auto dilation_depth = dilation;
    auto dilation_height = dilation;
    auto dilation_width = dilation;
    auto groups = input_channels;

    auto output = torch::empty({input.size(0), output_channels, 
                                input.size(2) * stride - 2 * padding + output_padding + kernel_size - dilation * (kernel_size - 1) - 1,
                                input.size(3) * stride - 2 * padding + output_padding + kernel_size - dilation * (kernel_size - 1) - 1,
                                input.size(4) * stride - 2 * padding + output_padding + kernel_size - dilation * (kernel_size - 1) - 1},
                                input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width,
        dilation_depth, dilation_height, dilation_width,
        groups,
        input.size(0),
        input.size(2),
        input.size(3),
        input.size(4),
        output.size(2),
        output.size(3),
        output.size(4)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                   int kernel_size, int stride, int padding, int output_padding, int dilation);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size,
            stride=stride, padding=padding, output_padding=output_padding,
            dilation=dilation, groups=groups, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x, self.conv_transpose3d.weight, self.conv_transpose3d.bias,
            self.conv_transpose3d.kernel_size[0], self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0], self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.dilation[0]
        )