import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose2d kernel
source = """
#include <torch/extension.h>

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int remaining = idx % (C_out * H_out * W_out);
    int c_out = remaining / (H_out * W_out);
    remaining %= (H_out * W_out);
    int h_out = remaining / W_out;
    int w_out = remaining % W_out;

    int c_in = c_out * groups;
    int weight_idx = c_in * C_out * kernel_h * kernel_w + c_out * kernel_h * kernel_w;
    float sum = 0.0f;

    for (int h = 0; h < kernel_h; h++) {
        int h_in_start = h_out * stride_h - h * dilation_h - pad_h;
        if (h_in_start < 0) h_in_start = 0;
        for (int w = 0; w < kernel_w; w++) {
            int w_in_start = w_out * stride_w - w * dilation_w - pad_w;
            if (w_in_start < 0) w_in_start = 0;
            if (h_in_start < H_in && w_in_start < W_in) {
                int input_idx = n * C * H_in * W_in + c_in + h_in_start * W_in + w_in_start;
                sum += input[input_idx] * weight[weight_idx];
            }
            weight_idx += 1;
        }
    }

    output[idx] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h,
    int stride_w,
    int pad_h,
    int pad_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0) / groups;
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int H_out = (H_in + 2 * pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int pad_h, int pad_w, int dilation_h, int dilation_w, int groups);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1],
            self.conv2d.dilation[0],
            self.conv2d.dilation[1],
            self.conv2d.groups
        )