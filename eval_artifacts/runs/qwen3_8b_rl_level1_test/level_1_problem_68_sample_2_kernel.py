import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int C_out,
    int D_in,
    int H_in,
    int W_in,
    int D_out,
    int H_out,
    int W_out,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    int output_pad_d,
    int output_pad_h,
    int output_pad_w,
    int groups,
    bool has_bias,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remaining = idx % (C_out * D_out * H_out * W_out);
    int c_out = remaining / (D_out * H_out * W_out);
    remaining %= (D_out * H_out * W_out);
    int d_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in_group = c_out * C_in / C_out;
    int c_in = c_out % C_out * C_in / C_out;

    int d_start = d_out * stride_d - pad_d;
    int h_start = h_out * stride_h - pad_h;
    int w_start = w_out * stride_w - pad_w;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_d; ++kd) {
        int d_in = d_start + kd;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_in = h_start + kh;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_in = w_start + kw;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                int weight_idx = c_out * (C_in / groups) * kernel_d * kernel_h * kernel_w +
                                 c_in_group * kernel_d * kernel_h * kernel_w +
                                 kd * kernel_h * kernel_w +
                                 kh * kernel_w +
                                 kw;

                sum += input[input_idx] * weight[weight_idx];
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
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pad_d,
    int pad_h,
    int pad_w,
    int output_pad_d,
    int output_pad_h,
    int output_pad_w,
    int groups
) {
    auto output = torch::empty({input.size(0), weight.size(0), 
        (input.size(2) - 1) * stride_d + kernel_d - 2 * pad_d + output_pad_d,
        (input.size(3) - 1) * stride_h + kernel_h - 2 * pad_h + output_pad_h,
        (input.size(4) - 1) * stride_w + kernel_w - 2 * pad_w + output_pad_w}, 
        input.options());

    int num_elements = output.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    bool has_bias = bias.defined();

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        weight.size(0),
        input.size(2),
        input.size(3),
        input.size(4),
        output.size(2),
        output.size(3),
        output.size(4),
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        pad_d,
        pad_h,
        pad_w,
        output_pad_d,
        output_pad_h,
        output_pad_w,
        groups,
        has_bias,
        has_bias ? bias.const_data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                   int kernel_d, int kernel_h, int kernel_w,
                                   int stride_d, int stride_h, int stride_w,
                                   int pad_d, int pad_h, int pad_w,
                                   int output_pad_d, int output_pad_h, int output_pad_w,
                                   int groups);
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
        kernel_d, kernel_h, kernel_w = self.conv_transpose3d.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose3d.stride
        pad_d, pad_h, pad_w = self.conv_transpose3d.padding
        output_pad_d, output_pad_h, output_pad_w = self.conv_transpose3d.output_padding
        groups = self.conv_transpose3d.groups
        
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            pad_d, pad_h, pad_w,
            output_pad_d, output_pad_h, output_pad_w,
            groups
        )