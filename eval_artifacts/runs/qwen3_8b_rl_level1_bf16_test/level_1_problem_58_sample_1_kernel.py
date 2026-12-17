import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cmath>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int padding_d,
    int padding_h,
    int padding_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w,
    int D_in, H_in, W_in,
    int D_out, H_out, W_out,
    int N, C_in, C_out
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

    int input_d_start = d_out * stride_d - padding_d - output_padding_d;
    int input_h_start = h_out * stride_h - padding_h - output_padding_h;
    int input_w_start = w_out * stride_w - padding_w - output_padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= D_in) continue;

        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= H_in) continue;

            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= W_in) continue;

                int input_idx = n * C_in * D_in * H_in * W_in +
                               ((c_out / groups) * C_in + (c_out % groups)) * D_in * H_in * W_in +
                               input_d * H_in * W_in +
                               input_h * W_in +
                               input_w;
                sum += input[input_idx] * weight[kd * kernel_h * kernel_w + kh * kernel_w + kw];
            }
        }
    }

    int output_idx = n * C_out * D_out * H_out * W_out +
                    c_out * D_out * H_out * W_out +
                    d_out * H_out * W_out +
                    h_out * W_out +
                    w_out;
    output[output_idx] = sum + (bias ? bias[c_out] : 0.0f);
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
    int padding_d,
    int padding_h,
    int padding_w,
    int output_padding_d,
    int output_padding_h,
    int output_padding_w
) {
    auto output = torch::empty({input.size(0), weight.size(0), input.size(2) + output_padding_d + kernel_d - 1 - padding_d,
                                input.size(3) + output_padding_h + kernel_h - 1 - padding_h,
                                input.size(4) + output_padding_w + kernel_w - 1 - padding_w}, input.options());

    int total_elements = output.numel();
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    int N = input.size(0);
    int C_in = input.size(1);
    int C_out = weight.size(0);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int D_out = output.size(2);
    int H_out = output.size(3);
    int W_out = output.size(4);

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        C_out,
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
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        N, C_in, C_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w, int output_padding_d, int output_padding_h, int output_padding_w);
"""

conv_transpose3d = load_inline(
    name='conv_transpose3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super().__init__()
        self.groups = groups
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.kernel_size[1],
            self.conv_transpose3d.kernel_size[2],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.output_padding[1],
            self.conv_transpose3d.output_padding[2]
        )