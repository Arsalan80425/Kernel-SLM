import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int D, int H, int W,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int padding_D, int padding_H, int padding_W,
    int output_padding_D, int output_padding_H, int output_padding_W,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    int n = idx / (C_out * D_out * H_out * W_out);
    int remainder = idx % (C_out * D_out * H_out * W_out);
    int c_out = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    int c_in = c_out * groups;
    int c_in_group = c_out % groups;

    int input_d_start = d_out * stride_D - padding_D;
    int input_h_start = h_out * stride_H - padding_H;
    int input_w_start = w_out * stride_W - padding_W;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_D; ++kd) {
        int input_d = input_d_start + kd;
        if (input_d < 0 || input_d >= D) continue;

        for (int kh = 0; kh < kernel_H; ++kh) {
            int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= H) continue;

            for (int kw = 0; kw < kernel_W; ++kw) {
                int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= W) continue;

                int input_idx = n * C * D * H * W +
                                c_in_group * C * D * H * W +
                                input_d * H * W +
                                input_h * W +
                                input_w;

                sum += input[input_idx] * weight[kd * kernel_H * kernel_W + kh * kernel_W + kw];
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
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;
    int stride_D = stride;
    int stride_H = stride;
    int stride_W = stride;
    int padding_D = padding;
    int padding_H = padding;
    int padding_W = padding;
    int output_padding_D = output_padding;
    int output_padding_H = output_padding;
    int output_padding_W = output_padding;

    int D_out = (D - 1) * stride_D + kernel_D - 2 * padding_D + output_padding_D;
    int H_out = (H - 1) * stride_H + kernel_H - 2 * padding_H + output_padding_H;
    int W_out = (W - 1) * stride_W + kernel_W - 2 * padding_W + output_padding_W;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int num_blocks = (N * C_out * D_out * H_out * W_out + 255) / 256;
    conv_transpose3d_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        output_padding_D, output_padding_H, output_padding_W,
        weight.size(1)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_ops.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.tensor([]),
            self.conv_transpose3d.kernel_size[0],
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.output_padding[0]
        )