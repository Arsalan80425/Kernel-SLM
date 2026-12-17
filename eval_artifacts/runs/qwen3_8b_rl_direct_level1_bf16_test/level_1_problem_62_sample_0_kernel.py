import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose + Pooling CUDA kernel
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int output_h, int output_w,
    int groups
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_h * output_w) return;

    int n = idx / (C * output_h * output_w);
    int remainder = idx % (C * output_h * output_w);
    int c = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    int input_h_start = oh * stride_h - padding_h;
    int input_w_start = ow * stride_w - padding_w;

    float sum = 0.0f;

    for (int i = 0; i < kernel_h; ++i) {
        int input_h = input_h_start + i * dilation_h;
        if (input_h < 0 || input_h >= H) continue;

        for (int j = 0; j < kernel_w; ++j) {
            int input_w = input_w_start + j * dilation_w;
            if (input_w < 0 || input_w >= W) continue;

            int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
            sum += input[input_idx];
        }
    }

    sum = warp_reduce_sum(sum);

    int output_idx = n * C * output_h * output_w + c * output_h * output_w + oh * output_w + ow;
    output[output_idx] = sum / (kernel_h * kernel_w);
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    int groups
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_h = (H + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int output_w = (W + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * C * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        output_h, output_w,
        groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w, int groups);
"""

# Load the CUDA extension
conv_transpose_pool = load_inline(
    name='conv_transpose_pool',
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
        kernel_h, kernel_w = self.conv2d.kernel_size
        stride_h, stride_w = self.conv2d.stride
        padding_h, padding_w = self.conv2d.padding
        dilation_h, dilation_w = self.conv2d.dilation
        groups = self.conv2d.groups
        return conv_transpose_pool.conv_transpose_pool_cuda(x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups)