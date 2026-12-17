import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int kernel_size, int stride, int padding, int dilation,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices for each kernel position
    float sum = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        int h_in_start = h_out * stride - k * dilation;
        int w_in_start = w_out * stride - k * dilation;

        // Apply padding
        if (h_in_start < 0) h_in_start += padding;
        if (w_in_start < 0) w_in_start += padding;
        if (h_in_start >= H_in) h_in_start -= padding;
        if (w_in_start >= W_in) w_in_start -= padding;

        // Check if within bounds
        if (h_in_start >= 0 && h_in_start < H_in && w_in_start >= 0 && w_in_start < W_in) {
            int c_in = c_out * kernel_size + k;
            if (c_in < C_in) {
                sum += input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in_start * W_in + w_in_start];
            }
        }
    }

    // Apply weight and store result
    output[idx] = sum * weight[c_out * C_in * kernel_size + k];
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int kernel_size = weight.size(2);
    int C_out = weight.size(0);
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + dilation * (kernel_size - 1) + 1;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + dilation * (kernel_size - 1) + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, kernel_size, stride, padding, dilation,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_cuda.conv_transpose2d_cuda(x, self.conv_transpose2d.weight, self.conv_transpose2d.stride[0], self.conv_transpose2d.padding[0], self.conv_transpose2d.dilation[0])