import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused conv transpose 3D kernel
source = """
#include <torch/extension.h>

__global__ void fused_conv_transpose3d_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int groups,
    int C_per_group,
    int D_kernel,
    int H_kernel,
    int W_kernel
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate 5D output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start indices
    int d_in_start = d_out * stride - padding;
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    // Calculate sum of input elements in window
    float sum = 0.0f;
    for (int kd = 0; kd < D_kernel; ++kd) {
        for (int kh = 0; kh < H_kernel; ++kh) {
            for (int kw = 0; kw < W_kernel; ++kw) {
                int d_in = d_in_start + kd;
                int h_in = h_in_start + kh;
                int w_in = w_in_start + kw;
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n * C * D_in * H_in * W_in +
                                   (c / groups) * D_in * H_in * W_in +
                                   d_in * H_in * W_in +
                                   h_in * W_in +
                                   w_in;
                    sum += input[input_idx];
                }
            }
        }
    }

    // Compute normalized sum
    float output_val = sum * (1.0f / (D_kernel * H_kernel * W_kernel));
    output[idx] = output_val;
}

torch::Tensor fused_conv_transpose3d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int groups
) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D");
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D_in = sizes[2], H_in = sizes[3], W_in = sizes[4];
    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, stride, padding,
        groups,
        C / groups,
        kernel_size, kernel_size, kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_transpose3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int groups);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.groups
        )