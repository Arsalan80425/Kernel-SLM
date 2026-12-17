import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d
source = """
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int output_padding_D,
    int output_padding_H,
    int output_padding_W,
    int groups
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

    int c_in = c_out * C / C_out;
    int group_size = C / groups;
    int c_in_group = c_in % group_size;
    int c_in_offset = c_in / group_size * group_size;
    int c_out_group = c_out % group_size;
    int c_out_offset = c_out / group_size * group_size;

    float sum = 0.0f;

    for (int d_in_start = 0; d_in_start < kernel_D; ++d_in_start) {
        int d_in = d_out * stride_D - padding_D - d_in_start;
        if (d_in < 0 || d_in >= D_in) continue;

        for (int h_in_start = 0; h_in_start < kernel_H; ++h_in_start) {
            int h_in = h_out * stride_H - padding_H - h_in_start;
            if (h_in < 0 || h_in >= H_in) continue;

            for (int w_in_start = 0; w_in_start < kernel_W; ++w_in_start) {
                int w_in = w_out * stride_W - padding_W - w_in_start;
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C * D_in * H_in * W_in +
                                c_in_offset + c_in_group +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;

                int weight_idx = c_out_offset + c_out_group +
                                 d_in_start * kernel_H * kernel_W +
                                 h_in_start * kernel_W +
                                 w_in_start;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    if (bias) {
        sum += bias[c_out_offset + c_out_group];
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int output_padding_D,
    int output_padding_H,
    int output_padding_W,
    int groups
) {
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int D_out = (D_in + 2 * padding_D - output_padding_D) / stride_D + 1;
    int H_out = (H_in + 2 * padding_H - output_padding_H) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - output_padding_W) / stride_W + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        output_padding_D, output_padding_H, output_padding_W,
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
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int output_padding_D,
    int output_padding_H,
    int output_padding_W,
    int groups
);
"""

# Load the CUDA extension
fused_op = load_inline(
    name='fused_op',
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
        return fused_op.conv_transpose3d_cuda(
            x,
            self.conv_transpose3d.weight,
            self.conv_transpose3d.bias if self.conv_transpose3d.bias is not None else torch.empty(0),
            self.conv_transpose3d.stride[0],
            self.conv_transpose3d.stride[1],
            self.conv_transpose3d.stride[2],
            self.conv_transpose3d.padding[0],
            self.conv_transpose3d.padding[1],
            self.conv_transpose3d.padding[2],
            self.conv_transpose3d.output_padding[0],
            self.conv_transpose3d.output_padding[1],
            self.conv_transpose3d.output_padding[2],
            self.conv_transpose3d.groups
        )