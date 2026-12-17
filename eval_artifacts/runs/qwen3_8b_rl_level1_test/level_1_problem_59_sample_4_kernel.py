import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>

__global__ void conv3d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int input_depth,
    int input_width,
    int input_height,
    int output_width,
    int output_height,
    int output_depth,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * output_channels * output_height * output_width * output_depth) {
        return;
    }

    // Decompose index into dimensions
    int n = idx / (output_channels * output_height * output_width * output_depth);
    int remaining = idx % (output_channels * output_height * output_width * output_depth);
    int c_out = remaining / (output_height * output_width * output_depth);
    remaining %= (output_height * output_width * output_depth);
    int h_out = remaining / (output_width * output_depth);
    remaining %= (output_width * output_depth);
    int w_out = remaining / output_depth;
    int d_out = remaining % output_depth;

    // Calculate input spatial positions
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;
    int d_start = d_out * stride - padding;

    // Compute sum for each group
    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) {
        int c_in = g * output_channels / groups;
        int input_offset = n * input_channels * input_width * input_height * input_depth +
                           c_in * input_width * input_height * input_depth +
                           h_start * input_width * input_depth +
                           w_start * input_depth +
                           d_start;

        for (int kh = 0; kh < kernel_size; ++kh) {
            int h_in = h_start + kh;
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w_in = w_start + kw;
                for (int kd = 0; kd < 1; ++kd) {
                    int d_in = d_start + kd;
                    if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width && d_in >= 0 && d_in < input_depth) {
                        sum += input[input_offset + h_in * input_width * input_depth + w_in * input_depth + d_in];
                    }
                }
            }
        }
    }

    int output_offset = n * output_channels * output_height * output_width * output_depth +
                        c_out * output_height * output_width * output_depth +
                        h_out * output_width * output_depth +
                        w_out * output_depth +
                        d_out;
    output[output_offset] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    int input_channels,
    int output_channels,
    int kernel_size,
    int stride,
    int padding,
    int groups
) {
    int input_depth = input.size(3);
    int input_width = input.size(2);
    int input_height = input.size(1);
    int batch_size = input.size(0);

    int output_depth = (input_depth + 2 * padding - kernel_size) / stride + 1;
    int output_width = (input_width + 2 * padding - kernel_size) / stride + 1;
    int output_height = (input_height + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, output_channels, output_height, output_width, output_depth}, input.options());

    int total_elements = batch_size * output_channels * output_height * output_width * output_depth;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_size,
        stride,
        padding,
        groups,
        input_depth,
        input_width,
        input_height,
        output_width,
        output_height,
        output_depth,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(torch::Tensor input, int input_channels, int output_channels, int kernel_size, int stride, int padding, int groups);
"""

# Load the CUDA extension
conv3d_extension = load_inline(
    name='conv3d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv3d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv3d_extension.conv3d_cuda(
            x,
            self.conv3d.in_channels,
            self.conv3d.out_channels,
            self.conv3d.kernel_size[0],
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.groups
        )