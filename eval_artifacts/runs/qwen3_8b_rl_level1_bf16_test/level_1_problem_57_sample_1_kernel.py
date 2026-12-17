import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups,
    bool has_bias,
    const float* bias,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c, int output_stride_h, int output_stride_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in = c_out * C_in / C_out;
    int group = c_out / (C_in / groups);
    int c_in_group = c_out % (C_in / groups);

    float sum = 0.0f;
    for (int dh = -padding; dh <= kernel_size - padding; dh++) {
        int h_in_start = h_out * stride - dh;
        for (int dw = -padding; dw <= kernel_size - padding; dw++) {
            int w_in_start = w_out * stride - dw;
            if (h_in_start >= 0 && h_in_start < H_in && w_in_start >= 0 && w_in_start < W_in) {
                int input_idx = n * input_stride_n + c_in * input_stride_c + h_in_start * input_stride_h + w_in_start * input_stride_w;
                sum += input[input_idx];
            }
        }
    }

    if (has_bias) sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups, bool has_bias, torch::Tensor bias) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = (C_in * groups) / (C_in / groups);
    int H_out = H_in * stride + 2 * padding + output_padding;
    int W_out = W_in * stride + 2 * padding + output_padding;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_size,
        stride,
        padding,
        output_padding,
        groups,
        has_bias,
        bias.const_data_ptr<float>(),
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int groups, bool has_bias, torch::Tensor bias);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.groups,
            self.conv_transpose2d.bias is not None,
            self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.empty(0)
        )