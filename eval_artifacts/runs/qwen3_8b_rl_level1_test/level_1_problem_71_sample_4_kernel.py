import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(const float* input, float* output, int N, int C, int H_in, int W_in, int C_out, int H_out, int W_out, 
                                        int kernel_size, int stride, int padding, int output_padding, int groups) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C_out * H_out * W_out) return;

    int n = index / (C_out * H_out * W_out);
    int remaining = index % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= H_out * W_out;
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in = c_out * groups;
    int c_out_idx = c_out % groups;
    int c_in_idx = c_in % groups;

    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int h_in = h_start; h_in < h_start + kernel_size; ++h_in) {
        for (int w_in = w_start; w_in < w_start + kernel_size; ++w_in) {
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C * H_in * W_in + c_in_idx * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx];
            }
        }
    }

    int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = C / groups;

    int H_out = (H_in + 2 * padding - output_padding) / stride + 1;
    int W_out = (W_in + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());
    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in, C_out, H_out, W_out,
        kernel_size, stride, padding, output_padding, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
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
        return conv_transpose_cuda.conv_transpose2d_cuda(x, self.conv_transpose2d.kernel_size[0], self.conv_transpose2d.stride[0], 
                                                        self.conv_transpose2d.padding[0], self.conv_transpose2d.output_padding[0], 
                                                        self.conv_transpose2d.groups)