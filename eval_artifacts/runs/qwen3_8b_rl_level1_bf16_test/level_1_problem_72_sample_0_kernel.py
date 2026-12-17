import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int input_channels,
    int output_channels,
    int kernel_depth, int kernel_height, int kernel_width,
    int stride_depth, int stride_height, int stride_width,
    int padding_depth, int padding_height, int padding_width,
    int output_padding_depth, int output_padding_height, int output_padding_width,
    int groups,
    int input_batch, int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int channels_per_group
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input_batch * output_channels * output_depth * output_height * output_width) return;

    int output_d = (idx / (output_channels * output_height * output_width)) % output_depth;
    int output_h = (idx / (output_channels * output_width)) % output_height;
    int output_w = (idx / output_channels) % output_width;
    int channel = idx % output_channels;
    int input_batch_idx = idx / (output_channels * output_depth * output_height * output_width);

    int input_d_start = output_d - (kernel_depth - 1) - padding_depth - output_padding_depth;
    if (input_d_start < 0) input_d_start = 0;
    if (input_d_start >= input_depth) return;

    float sum = 0.0f;

    for (int i = threadIdx.x; i < channels_per_group; i += blockDim.x) {
        float4 w = __ldg(&weight[i * kernel_depth * kernel_height * kernel_width]);
        int input_idx = input_batch_idx * input_channels * input_depth * input_height * input_width +
                        i * input_depth * input_height * input_width +
                        input_d_start * input_height * input_width +
                        output_h * input_width +
                        output_w;
        sum += w.x * input[input_idx];
    }

    sum += bias[channel];
    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int groups
) {
    int input_channels = input.size(1);
    int output_channels = weight.size(0);
    int kernel_depth = kernel_size[0], kernel_height = kernel_size[1], kernel_width = kernel_size[2];
    int stride_depth = stride[0], stride_height = stride[1], stride_width = stride[2];
    int padding_depth = padding[0], padding_height = padding[1], padding_width = padding[2];
    int output_padding_depth = output_padding[0], output_padding_height = output_padding[1], output_padding_width = output_padding[2];

    int output_depth = (input.size(2) + 2 * padding_depth - output_padding_depth) / stride_depth + 1;
    int output_height = (input.size(3) + 2 * padding_height - output_padding_height) / stride_height + 1;
    int output_width = (input.size(4) + 2 * padding_width - output_padding_width) / stride_width + 1;

    int input_batch = input.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_size = input_batch * output_channels * output_depth * output_height * output_width;
    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int channels_per_group = input_channels / groups;
    int block_size = 256;
    int grid_size = (output_size + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_depth, kernel_height, kernel_width,
        stride_depth, stride_height, stride_width,
        padding_depth, padding_height, padding_width,
        output_padding_depth, output_padding_height, output_padding_width,
        groups,
        input_batch, input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        channels_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> kernel_size,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int groups
);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_ext.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([]),
            self.conv_transpose3d.kernel_size,
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding,
            self.conv_transpose3d.groups
        )