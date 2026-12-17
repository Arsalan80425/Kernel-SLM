import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C_in,
    int H_in,
    int W_in,
    int D_in,
    int C_out,
    int H_out,
    int W_out,
    int D_out,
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
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out * D_out) return;

    int n = idx / (C_out * H_out * W_out * D_out);
    int remainder = idx % (C_out * H_out * W_out * D_out);
    int c_out = remainder / (H_out * W_out * D_out);
    remainder %= (H_out * W_out * D_out);
    int d_out = remainder / (W_out * H_out);
    remainder %= (W_out * H_out);
    int w_out = remainder / H_out;
    int h_out = remainder % H_out;

    int c_in = c_out * C_in / C_out;
    int kernel_start_D = d_out * stride_D - padding_D;
    int kernel_start_H = h_out * stride_H - padding_H;
    int kernel_start_W = w_out * stride_W - padding_W;

    float sum = 0.0f;

    for (int d_in = kernel_start_D; d_in < kernel_start_D + kernel_D; d_in += dilation_D) {
        if (d_in < 0 || d_in >= D_in) continue;
        for (int h_in = kernel_start_H; h_in < kernel_start_H + kernel_H; h_in += dilation_H) {
            if (h_in < 0 || h_in >= H_in) continue;
            for (int w_in = kernel_start_W; w_in < kernel_start_W + kernel_W; w_in += dilation_W) {
                if (w_in < 0 || w_in >= W_in) continue;

                int input_idx = n * C_in * H_in * W_in * D_in +
                                c_in * H_in * W_in * D_in +
                                h_in * W_in * D_in +
                                w_in * D_in +
                                d_in;

                int weight_idx = c_out * C_in / groups * kernel_D * kernel_H * kernel_W +
                                 (c_in % groups) * kernel_D * kernel_H * kernel_W +
                                 d_in * kernel_H * kernel_W +
                                 h_in * kernel_W +
                                 w_in;

                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose3d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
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
    int H_in = input.size(2);
    int W_in = input.size(3);
    int D_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = weight.size(2);
    int kernel_H = weight.size(3);
    int kernel_W = weight.size(4);

    int H_out = (H_in + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int W_out = (W_in + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;
    int D_out = (D_in + 2 * padding_D - dilation_D * (kernel_D - 1) - 1) / stride_D + 1;

    auto output = torch::empty({N, C_out, H_out, W_out, D_out}, input.options());

    int total_elements = N * C_out * H_out * W_out * D_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        H_in,
        W_in,
        D_in,
        C_out,
        H_out,
        W_out,
        D_out,
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        padding_D,
        padding_H,
        padding_W,
        dilation_D,
        dilation_H,
        dilation_W,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_cuda(torch::Tensor input, torch::Tensor weight, int stride_D, int stride_H, int stride_W, int padding_D, int padding_H, int padding_W, int dilation_D, int dilation_H, int dilation_W, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.conv3d.kernel_size
        stride = self.conv3d.stride
        padding = self.conv3d.padding
        dilation = self.conv3d.dilation
        groups = self.conv3d.groups

        return conv_transpose3d.conv_transpose3d_cuda(
            x,
            self.conv3d.weight,
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            groups
        )