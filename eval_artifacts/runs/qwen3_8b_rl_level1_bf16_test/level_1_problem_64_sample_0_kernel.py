import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose_1d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    int num_output_elements,
    int channels,
    int spatial_size
) {
    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= num_output_elements) return;

    // Calculate output batch and spatial indices
    int output_batch = output_idx / (channels * spatial_size);
    int remaining = output_idx % (channels * spatial_size);
    int output_channel = remaining / spatial_size;
    int output_spatial = remaining % spatial_size;

    // Calculate input batch and spatial indices
    int input_spatial_start = output_spatial * stride - padding - output_padding;
    if (input_spatial_start < 0) input_spatial_start = 0;

    // Apply bias if present
    float val = 0.0f;
    if (bias) {
        val = bias[output_channel];
    }

    // Accumulate weighted sum
    for (int k = 0; k < kernel_size; ++k) {
        int input_spatial = input_spatial_start + k;
        if (input_spatial >= 0 && input_spatial < spatial_size) {
            int input_channel = output_channel * groups + (input_spatial % groups);
            int input_offset = output_batch * channels * spatial_size + input_channel * spatial_size + input_spatial;
            float input_val = input[input_offset];
            val += input_val * weight[output_channel * kernel_size + k];
        }
    }

    output[output_idx] = val;
}

torch::Tensor conv_transpose_1d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    auto output = torch::empty_like(input);
    int num_output_elements = input.size(0) * weight.size(0) * input.size(2);
    int channels = input.size(1);
    int spatial_size = input.size(2);

    int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;

    conv_transpose_1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        num_output_elements,
        channels,
        spatial_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_1d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Compile and load the CUDA extension
conv_transpose_1d = load_inline(
    name='conv_transpose_1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_1d.conv_transpose_1d_cuda(
            x,
            self.conv1d_transpose.weight,
            self.conv1d_transpose.bias if self.conv1d_transpose.bias is not None else torch.empty(0),
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.output_padding[0],
            self.conv1d_transpose.groups
        )