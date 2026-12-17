import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d + Add
source = """
#include <torch/extension.h>

__global__ void fused_conv3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int S_D,
    int S_H,
    int S_W,
    int P_D,
    int P_H,
    int P_W,
    int Dilation_D,
    int Dilation_H,
    int Dilation_W,
    int groups,
    int channels_per_group,
    int kernel_volume
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_in * H_in * W_in) return;

    int n = idx / (C_out * D_in * H_in * W_in);
    int remainder = idx % (C_out * D_in * H_in * W_in);
    int c_out = remainder / (D_in * H_in * W_in);
    remainder %= (D_in * H_in * W_in);
    int d_out = remainder / (H_in * W_in);
    remainder %= (H_in * W_in);
    int h_out = remainder / W_in;
    int w_out = remainder % W_in;

    int c_in = c_out * channels_per_group;
    int g = c_out / channels_per_group;

    float sum = 0.0f;

    for (int kd = 0; kd < kernel_D; ++kd) {
        int d_start = d_out * S_D - P_D + kd * Dilation_D;
        if (d_start < 0 || d_start >= D_in) continue;

        for (int kh = 0; kh < kernel_H; ++kh) {
            int h_start = h_out * S_H - P_H + kh * Dilation_H;
            if (h_start < 0 || h_start >= H_in) continue;

            for (int kw = 0; kw < kernel_W; ++kw) {
                int w_start = w_out * S_W - P_W + kw * Dilation_W;
                if (w_start < 0 || w_start >= W_in) continue;

                int c_in_idx = c_in + g * channels_per_group;
                if (c_in_idx >= C_in) continue;

                int input_idx = ((n * C_in + c_in_idx) * D_in + d_start) * H_in * W_in +
                               h_start * W_in + w_start;
                sum += weight[((g * channels_per_group + c_in_idx) * kernel_volume) +
                             (kd * kernel_H * kernel_W + kh * kernel_W + kw)];
            }
        }
    }

    sum += bias[c_out];
    output[idx] = sum;
}

torch::Tensor fused_conv3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int dilation_D,
    int dilation_H,
    int dilation_W,
    int groups
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int channels_per_group = C_in / groups;

    int total_output = N * C_out * D_in * H_in * W_in;
    auto output = torch::empty({N, C_out, D_in, H_in, W_in}, input.options());

    int kernel_volume = kernel_D * kernel_H * kernel_W;
    int block_size = 256;
    int grid_size = (total_output + block_size - 1) / block_size;

    fused_conv3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        padding_D, padding_H, padding_W,
        dilation_D, dilation_H, dilation_W,
        groups,
        channels_per_group,
        kernel_volume
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_D, int kernel_H, int kernel_W, int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W, int dilation_D, int dilation_H, int dilation_W, int groups);
"""

# Load the CUDA extension
fused_conv3d = load_inline(
    name='fused_conv3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_D, kernel_H, kernel_W = self.conv3d.kernel_size
        stride_D, stride_H, stride_W = self.conv3d.stride
        padding_D, padding_H, padding_W = self.conv3d.padding
        dilation_D, dilation_H, dilation_W = self.conv3d.dilation
        groups = self.conv3d.groups
        return fused_conv3d.fused_conv3d_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.tensor([], device=x.device),
            kernel_D, kernel_H, kernel_W,
            stride_D, stride_H, stride_W,
            padding_D, padding_H, padding_W,
            dilation_D, dilation_H, dilation_W,
            groups
        )