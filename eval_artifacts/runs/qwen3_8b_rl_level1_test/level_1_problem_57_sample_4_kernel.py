import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, float* output, int batch_size, int in_channels, int in_h, int in_w, int out_channels, int kernel_size, int stride, int padding, int output_padding, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * in_h * in_w) return;

    int n = idx / (out_channels * in_h * in_w);
    int remainder = idx % (out_channels * in_h * in_w);
    int c = remainder / (in_h * in_w);
    remainder %= (in_h * in_w);
    int h = remainder / in_w;
    int w = remainder % in_w;

    int group_size = in_channels / groups;
    int c_in_group = c % group_size;
    int g = c / group_size;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_h = h * stride - output_padding - kh;
            int input_w = w * stride - output_padding - kw;
            if (input_h >= 0 && input_h < in_h && input_w >= 0 && input_w < in_w) {
                int input_idx = n * in_channels * in_h * in_w + (g * group_size + c_in_group) * in_h * in_w + input_h * in_w + input_w;
                sum += input[input_idx];
            }
        }
    }
    output[idx] = sum / kernel_size;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_h = input.size(2);
    int in_w = input.size(3);
    int out_channels = groups * kernel_size * kernel_size;

    auto output = torch::empty({batch_size, out_channels, in_h, in_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_h,
        in_w,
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
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups);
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
        return conv_transpose2d_extension.conv_transpose2d_cuda(x, self.conv_transpose2d.kernel_size[0], self.conv_transpose2d.stride[0], self.conv_transpose2d.padding[0], self.conv_transpose2d.output_padding[0], self.conv_transpose2d.groups)