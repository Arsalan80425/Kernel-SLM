import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for 3D transposed convolution
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    bool has_bias,
    const float* bias,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Decompose index into output dimensions
    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    // Calculate input indices with padding and output padding
    int d_in_start = d_out * stride_d - padding_d;
    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    int d_in_end = d_in_start + kernel_d;
    int h_in_end = h_in_start + kernel_h;
    int w_in_end = w_in_start + kernel_w;

    // Apply output padding
    d_in_start += output_padding_d;
    d_in_end += output_padding_d;
    h_in_start += output_padding_h;
    h_in_end += output_padding_h;
    w_in_start += output_padding_w;
    w_in_end += output_padding_w;

    float sum = 0.0f;

    for (int c_in = 0; c_in < C_in / groups; ++c_in) {
        int c_out_start = c_out * groups;
        int c_out_end = c_out_start + (C_in / groups);
        int c_in_idx = c_in * groups + (n % groups);

        for (int dd = d_in_start; dd < d_in_end; ++dd) {
            for (int dh = h_in_start; dh < h_in_end; ++dh) {
                for (int dw = w_in_start; dw < w_in_end; ++dw) {
                    if (dd >= 0 && dd < D_in && dh >= 0 && dh < H_in && dw >= 0 && dw < W_in) {
                        int input_idx = n * C_in * D_in * H_in * W_in +
                                      c_in_idx * D_in * H_in * W_in +
                                      dd * H_in * W_in +
                                      dh * W_in +
                                      dw;
                        int weight_idx = c_out_start * C_in * kernel_d * kernel_h * kernel_w +
                                         c_in * kernel_d * kernel_h * kernel_w +
                                         (dd - d_in_start) * kernel_h * kernel_w +
                                         (dh - h_in_start) * kernel_w +
                                         (dw - w_in_start);
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }

    if (has_bias) sum += bias[c_out];

    int output_idx = n * C_out * D_out * H_out * W_out +
                     c_out * D_out * H_out * W_out +
                     d_out * H_out * W_out +
                     h_out * W_out +
                     w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups
) {
    // Determine output dimensions
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int kernel_d = weight.size(2);
    int kernel_h = weight.size(3);
    int kernel_w = weight.size(4);
    int stride_d = stride.size() > 0 ? stride[0] : 1;
    int stride_h = stride.size() > 1 ? stride[1] : 1;
    int stride_w = stride.size() > 2 ? stride[2] : 1;
    int padding_d = padding.size() > 0 ? padding[0] : 0;
    int padding_h = padding.size() > 1 ? padding[1] : 0;
    int padding_w = padding.size() > 2 ? padding[2] : 0;
    int output_padding_d = output_padding.size() > 0 ? output_padding[0] : 0;
    int output_padding_h = output_padding.size() > 1 ? output_padding[1] : 0;
    int output_padding_w = output_padding.size() > 2 ? output_padding[2] : 0;

    int D_out = (D_in - 1) * stride_d + kernel_d - 2 * padding_d + output_padding_d;
    int H_out = (H_in - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int W_out = (W_in - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({input.size(0), weight.size(0), D_out, H_out, W_out}, input.options());

    bool has_bias = bias.defined();

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        D_in,
        H_in,
        W_in,
        weight.size(0),
        D_out,
        H_out,
        W_out,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        padding_d,
        padding_h,
        padding_w,
        output_padding_d,
        output_padding_h,
        output_padding_w,
        has_bias,
        has_bias ? bias.const_data_ptr<float>() : nullptr,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    std::vector<int64_t> stride,
    std::vector<int64_t> padding,
    std::vector<int64_t> output_padding,
    int64_t groups
);
"""

# Load the CUDA extension
conv_transpose3d = load_inline(
    name='conv_transpose3d',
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
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride,
            self.conv_transpose3d.padding,
            self.conv_transpose3d.output_padding,
            self.conv_transpose3d.groups
        )