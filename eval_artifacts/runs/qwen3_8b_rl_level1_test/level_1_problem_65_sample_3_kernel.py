import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose2d with bias
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int B,
    int C,
    int H_out,
    int W_out,
    int H_in,
    int W_in,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int groups,
    bool has_bias,
    float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Calculate input window
    int input_i_start = i * stride_h - padding_h;
    int input_j_start = j * stride_w - padding_w;
    int input_i_end = input_i_start + kernel_h;
    int input_j_end = input_j_start + kernel_w;

    // Clamp window to valid input range
    input_i_start = max(input_i_start, 0);
    input_j_start = max(input_j_start, 0);
    input_i_end = min(input_i_end, H_in);
    input_j_end = min(input_j_end, W_in);

    float sum = 0.0f;

    // Apply kernel
    for (int ki = input_i_start; ki < input_i_end; ++ki) {
        for (int kj = input_j_start; kj < input_j_end; ++kj) {
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + ki * W_in + kj;
            sum += input[input_idx];
        }
    }

    // Apply bias if present
    if (has_bias) {
        sum += bias[c];
    }

    output[idx] = sum;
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
    int output_padding_w,
    int groups,
    bool has_bias,
    torch::Tensor bias
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int B = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    torch::Tensor output = torch::empty({B, C, H_out, W_out}, input.options());

    int total_elements = B * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B,
        C,
        H_out,
        W_out,
        H_in,
        W_in,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        groups,
        has_bias,
        bias.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w, int groups, bool has_bias, torch::Tensor bias);
"""

# Load the CUDA extension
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
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        output_padding_h, output_padding_w = self.conv_transpose2d.output_padding
        groups = self.conv_transpose2d.groups
        has_bias = self.conv_transpose2d.bias is not None

        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            output_padding_h,
            output_padding_w,
            groups,
            has_bias,
            self.conv_transpose2d.bias if has_bias else torch.tensor([])
        )