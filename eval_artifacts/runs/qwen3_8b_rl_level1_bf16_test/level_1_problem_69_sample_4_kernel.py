import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int M, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups, bool has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * C_out * H_out * W_out) return;

    int batch = idx / (C_out * H_out * W_out);
    int remainder = idx % (C_out * H_out * W_out);
    int c_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in_per_group = C_in / groups;
    int c_in_start = c_out * c_in_per_group;
    int c_in_end = c_in_start + c_in_per_group;

    float sum = 0.0f;
    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        int input_h_start = h_out * stride_h - padding_h - (kernel_h - 1) * dilation_h;
        int input_w_start = w_out * stride_w - padding_w - (kernel_w - 1) * dilation_w;

        for (int h_out_k = 0; h_out_k < kernel_h; ++h_out_k) {
            int input_h = input_h_start + h_out_k * dilation_h;
            if (input_h < 0 || input_h >= H_in) continue;
            for (int w_out_k = 0; w_out_k < kernel_w; ++w_out_k) {
                int input_w = input_w_start + w_out_k * dilation_w;
                if (input_w < 0 || input_w >= W_in) continue;

                int input_idx = batch * C_in * H_in * W_in +
                               c_in * H_in * W_in +
                               input_h * W_in +
                               input_w;
                sum += input[input_idx] * weight[(c_out * c_in_per_group) * kernel_h * kernel_w +
                                                 h_out_k * kernel_w + w_out_k];
            }
        }
    }

    int output_idx = batch * C_out * H_out * W_out +
                     c_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum + (has_bias ? bias[c_out] : 0.0f);
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups
) {
    auto input_contig = input.contiguous();
    auto weight_contig = weight.contiguous();
    auto bias_contig = bias.contiguous();

    int M = input_contig.size(0);
    int C_in = input_contig.size(1);
    int H_in = input_contig.size(2);
    int W_in = input_contig.size(3);
    int C_out = weight_contig.size(0);
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1)) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1)) / stride_w + 1;

    auto output = torch::empty({M, C_out, H_out, W_out}, input_contig.options());

    int total_elements = M * C_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    bool has_bias = bias.defined();

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input_contig.data_ptr<float>(),
        weight_contig.data_ptr<float>(),
        has_bias ? bias_contig.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        M, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups,
        has_bias
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                   int kernel_h, int kernel_w,
                                   int stride_h, int stride_w,
                                   int padding_h, int padding_w,
                                   int dilation_h, int dilation_w,
                                   int groups);
"""

# Load the CUDA extension
conv_transpose2d_ext = load_inline(
    name='conv_transpose2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.conv_transpose2d.kernel_size
        stride_h, stride_w = self.conv_transpose2d.stride
        padding_h, padding_w = self.conv_transpose2d.padding
        dilation_h, dilation_w = self.conv_transpose2d.dilation
        groups = self.conv_transpose2d.groups
        bias = self.conv_transpose2d.bias if self.conv_transpose2d.bias is not None else torch.tensor([], dtype=x.dtype)
        return conv_transpose2d_ext.conv_transpose2d_cuda(x, self.conv_transpose2d.weight, bias, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups)