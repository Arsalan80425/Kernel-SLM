import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d with asymmetric kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int B, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= B * C_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = index / (C_out * H_out * W_out);
    int remainder = index % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window positions
    int h_start = h_out * stride_h - padding_h;
    int w_start = w_out * stride_w - padding_w;
    int h_end = h_start + kernel_h;
    int w_end = w_start + kernel_w;

    // Clamp window within input bounds
    h_start = max(h_start, 0);
    w_start = max(w_start, 0);
    h_end = min(h_end, H_in);
    w_end = min(w_end, W_in);

    // Compute sum over valid input window
    float sum = 0.0f;
    for (int h_in = h_start; h_in < h_end; ++h_in) {
        for (int w_in = w_start; w_in < w_end; ++w_in) {
            int input_idx = n * C_in * H_in * W_in +
                           c_out * H_in * W_in +
                           h_in * W_in +
                           w_in;
            sum += input[input_idx];
        }
    }

    // Apply output padding
    int final_h_out = h_out + output_padding_h;
    int final_w_out = w_out + output_padding_w;
    int output_idx = n * C_out * H_out * W_out +
                   c_out * H_out * W_out +
                   final_h_out * W_out +
                   final_w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = input.size(1);
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int total_elements = B * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
);
"""

# Load CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k_h, k_w = self.conv_transpose2d.kernel_size
        s_h, s_w = self.conv_transpose2d.stride
        p_h, p_w = self.conv_transpose2d.padding
        o_h, o_w = self.conv_transpose2d.output_padding

        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            k_h,
            k_w,
            s_h,
            s_w,
            p_h,
            p_w,
            o_h,
            o_w
        )