import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D convolution
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_channels,
    int input_width,
    int input_height,
    int input_depth,
    int kernel_width,
    int kernel_height,
    int kernel_depth,
    int stride_width,
    int stride_height,
    int stride_depth,
    int padding_width,
    int padding_height,
    int padding_depth,
    int dilation_width,
    int dilation_height,
    int dilation_depth,
    int groups,
    int output_width,
    int output_height,
    int output_depth,
    int output_channels
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = output_channels * output_width * output_height * output_depth;
    if (idx >= total_elements) return;

    // Calculate output indices
    int n = idx / (output_width * output_height * output_depth);
    int remainder = idx % (output_width * output_height * output_depth);
    int dw = remainder / (output_height * output_depth);
    remainder %= (output_height * output_depth);
    int dh = remainder / output_depth;
    int dd = remainder % output_depth;

    // Calculate input start positions
    int iw_start = dw * stride_width - padding_width;
    int ih_start = dh * stride_height - padding_height;
    int id_start = dd * stride_depth - padding_depth;

    float sum = 0.0f;

    // Iterate over kernel dimensions
    for (int kw = 0; kw < kernel_width; ++kw) {
        for (int kh = 0; kh < kernel_height; ++kh) {
            for (int kd = 0; kd < kernel_depth; ++kd) {
                int iw = iw_start + kw * dilation_width;
                int ih = ih_start + kh * dilation_height;
                int id = id_start + kd * dilation_depth;

                if (iw >= 0 && iw < input_width && ih >= 0 && ih < input_height && id >= 0 && id < input_depth) {
                    int c = (n * input_channels + kw * kernel_height * kernel_depth + kh * kernel_depth + kd) / groups;
                    int w_offset = c * input_channels * kernel_width * kernel_height * kernel_depth;
                    int input_offset = iw * input_channels * input_height * input_depth + c + w_offset;
                    sum += input[input_offset] * weight[w_offset + kw * kernel_height * kernel_depth + kh * kernel_depth + kd];
                }
            }
        }
    }

    if (bias) {
        sum += bias[n % output_channels];
    }

    output[idx] = sum;
}

torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_width,
    int stride_height,
    int stride_depth,
    int padding_width,
    int padding_height,
    int padding_depth,
    int dilation_width,
    int dilation_height,
    int dilation_depth,
    int groups
) {
    int input_channels = input.size(1);
    int input_width = input.size(2);
    int input_height = input.size(3);
    int input_depth = input.size(4);

    int kernel_width = weight.size(2);
    int kernel_height = weight.size(3);
    int kernel_depth = weight.size(4);

    int output_width = (input_width + 2 * padding_width - dilation_width * (kernel_width - 1) - 1) / stride_width + 1;
    int output_height = (input_height + 2 * padding_height - dilation_height * (kernel_height - 1) - 1) / stride_height + 1;
    int output_depth = (input_depth + 2 * padding_depth - dilation_depth * (kernel_depth - 1) - 1) / stride_depth + 1;

    int output_channels = weight.size(0);
    int total_elements = output_channels * output_width * output_height * output_depth;

    auto output = torch::empty({input.size(0), output_channels, output_width, output_height, output_depth}, input.options());

    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        input_width,
        input_height,
        input_depth,
        kernel_width,
        kernel_height,
        kernel_depth,
        stride_width,
        stride_height,
        stride_depth,
        padding_width,
        padding_height,
        padding_depth,
        dilation_width,
        dilation_height,
        dilation_depth,
        groups,
        output_width,
        output_height,
        output_depth,
        output_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_width,
    int stride_height,
    int stride_depth,
    int padding_width,
    int padding_height,
    int padding_depth,
    int dilation_width,
    int dilation_height,
    int dilation_depth,
    int groups
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv3d.weight
        bias = self.conv3d.bias
        groups = self.conv3d.groups

        stride_width = self.conv3d.stride[0]
        stride_height = self.conv3d.stride[1]
        stride_depth = self.conv3d.stride[2]

        padding_width = self.conv3d.padding[0]
        padding_height = self.conv3d.padding[1]
        padding_depth = self.conv3d.padding[2]

        dilation_width = self.conv3d.dilation[0]
        dilation_height = self.conv3d.dilation[1]
        dilation_depth = self.conv3d.dilation[2]

        return conv3d_extension.conv3d_cuda(
            x,
            weight,
            bias,
            stride_width,
            stride_height,
            stride_depth,
            padding_width,
            padding_height,
            padding_depth,
            dilation_width,
            dilation_height,
            dilation_depth,
            groups
        )