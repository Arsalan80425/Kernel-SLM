import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * (height_out + 2 * output_padding) * (width_out + 2 * output_padding);
    if (index >= total_elements) return;

    // Calculate output indices
    int n = index / (out_channels * (height_out + 2 * output_padding) * (width_out + 2 * output_padding));
    int c = (index / ((height_out + 2 * output_padding) * (width_out + 2 * output_padding))) % out_channels;
    int h_out = (index / (width_out + 2 * output_padding)) % (height_out + 2 * output_padding);
    int w_out = index % (width_out + 2 * output_padding);

    // Calculate input indices
    int c_in = c * kernel_size * kernel_size / groups;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_in_start + i;
            int w_in = w_in_start + j;
            if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                int input_idx = n * in_channels * height_in * width_in + c_in * height_in * width_in + h_in * width_in + w_in;
                sum += input[input_idx] * weight[c * kernel_size * kernel_size / groups + i * kernel_size + j];
            }
        }
    }

    if (bias) {
        sum += bias[c];
    }

    output[index] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);

    int kernel_size = weight.size(2);
    int out_channels = weight.size(0);
    int groups = in_channels / out_channels;

    int height_out = (height_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int width_out = (width_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, height_out, width_out}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
conv_transpose2d_extension = load_inline(
    name='conv_transpose2d_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d_extension.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([]),
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0]
        )