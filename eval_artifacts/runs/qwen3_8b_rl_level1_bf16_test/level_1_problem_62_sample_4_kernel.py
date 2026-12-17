import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d + Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_h,
    int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_h * output_w) return;

    // Calculate input indices
    int n = idx / (C * output_h * output_w);
    int rem = idx % (C * output_h * output_w);
    int c = rem / (output_h * output_w);
    rem %= output_h * output_w;
    int oh = rem / output_w;
    int ow = rem % output_w;

    int input_h_start = oh * stride_h - padding_h;
    int input_w_start = ow * stride_w - padding_w;

    float sum = 0.0f;

    for (int i = 0; i < kernel_h; ++i) {
        int input_h = input_h_start + i * stride_h;
        if (input_h < 0 || input_h >= H) continue;

        for (int j = 0; j < kernel_w; ++j) {
            int input_w = input_w_start + j * stride_w;
            if (input_w < 0 || input_w >= W) continue;

            int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
            int weight_idx = (i * kernel_w + j) * C + c;

            sum += input[input_idx] * weight[weight_idx];
        }
    }

    sum += bias[c];
    output[idx] = sum;
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * C * output_h * output_w;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
"""

# Compile and load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv_transpose_pool_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias,
            self.conv2d.kernel_size[0],
            self.conv2d.kernel_size[1],
            self.conv2d.stride[0],
            self.conv2d.stride[1],
            self.conv2d.padding[0],
            self.conv2d.padding[1]
        )