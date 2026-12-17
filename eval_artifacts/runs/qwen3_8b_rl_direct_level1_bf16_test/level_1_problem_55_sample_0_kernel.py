import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose2d and Pooling CUDA kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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
    int batch_size,
    int in_channels,
    int in_height,
    int in_width,
    int out_channels,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int kernel_dilation,
    int stride_dilation,
    int pool_kernel_size,
    int pool_stride,
    int pool_padding
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * out_channels * in_height * in_width) return;

    int b = index / (out_channels * in_height * in_width);
    int remaining = index % (out_channels * in_height * in_width);
    int c = remaining / (in_height * in_width);
    remaining %= (in_height * in_width);
    int h = remaining / in_width;
    int w = remaining % in_width;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int input_h_start = h * stride - kh * kernel_dilation - padding;
        if (input_h_start < 0) continue;
        if (input_h_start >= in_height) continue;

        for (int kw = 0; kw < kernel_size; ++kw) {
            int input_w_start = w * stride - kw * kernel_dilation - padding;
            if (input_w_start < 0) continue;
            if (input_w_start >= in_width) continue;

            int input_idx = b * in_channels * in_height * in_width +
                            c * in_height * in_width +
                            input_h_start * in_width +
                            input_w_start;

            sum += input[input_idx];
        }
    }

    sum = warp_reduce_sum(sum);

    if (threadIdx.x % WARP_SIZE == 0) {
        int pool_start_h = h * stride - padding;
        int pool_end_h = pool_start_h + pool_kernel_size;
        int pool_start_w = w * stride - padding;
        int pool_end_w = pool_start_w + pool_kernel_size;

        float pool_sum = 0.0f;
        for (int ph = pool_start_h; ph < pool_end_h; ++ph) {
            for (int pw = pool_start_w; pw < pool_end_w; ++pw) {
                int input_idx = b * in_channels * in_height * in_width +
                                c * in_height * in_width +
                                ph * in_width +
                                pw;
                pool_sum += input[input_idx];
            }
        }

        pool_sum = warp_reduce_sum(pool_sum);

        if (threadIdx.x == 0) {
            int output_idx = b * out_channels * in_height * in_width +
                            c * in_height * in_width +
                            h * in_width +
                            w;
            output[output_idx] = pool_sum / (pool_kernel_size * pool_kernel_size);
        }
    }
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int kernel_dilation,
    int stride_dilation,
    int pool_kernel_size,
    int pool_stride,
    int pool_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int in_height = input.size(2);
    int in_width = input.size(3);

    int out_channels = in_channels;
    int out_height = (in_height + 2 * padding + output_padding - kernel_size) / stride + 1;
    int out_width = (in_width + 2 * padding + output_padding - kernel_size) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, out_height, out_width}, input.options());

    int total_elements = batch_size * out_channels * in_height * in_width;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        in_height,
        in_width,
        out_channels,
        kernel_size,
        stride,
        padding,
        output_padding,
        kernel_dilation,
        stride_dilation,
        pool_kernel_size,
        pool_stride,
        pool_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, int kernel_dilation, int stride_dilation, int pool_kernel_size, int pool_stride, int pool_padding);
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_pool.conv_transpose_pool_cuda(
            x,
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.output_padding[0],
            self.conv2d.dilation[0],
            self.conv2d.stride[0],
            2,
            2,
            0
        )