import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + MaxPool3d + Sum operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_maxpool_sum_kernel(
    const float* input, float* output,
    int input_channels, int output_channels,
    int input_depth, int input_height, int input_width,
    int kernel_size_d, kernel_size_h, kernel_size_w,
    int stride_d, stride_h, stride_w,
    int padding_d, padding_h, padding_w,
    int output_depth, int output_height, int output_width
) {
    const int n = blockIdx.x;
    const int c_out = blockIdx.y;
    const int d_out = blockIdx.z;

    const int d_in = d_out * stride_d - padding_d;
    const int h_in = (c_out * stride_h - padding_h) / input_channels;
    const int w_in = (c_out * stride_w - padding_w) / input_channels;

    const float* input_n = input + n * input_channels * input_depth * input_height * input_width;
    float* output_n = output + n * output_channels * output_depth * output_height * output_width;

    const int c_in_start = c_out * input_channels / output_channels;
    const int c_in_end = (c_out + 1) * input_channels / output_channels;

    float sum = 0.0f;

    for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
        const int input_d_start = d_in;
        const int input_h_start = h_in;
        const int input_w_start = w_in;

        for (int kd = 0; kd < kernel_size_d; ++kd) {
            for (int kh = 0; kh < kernel_size_h; ++kh) {
                for (int kw = 0; kw < kernel_size_w; ++kw) {
                    const int input_d = input_d_start + kd;
                    const int input_h = input_h_start + kh;
                    const int input_w = input_w_start + kw;

                    if (input_d >= 0 && input_d < input_depth &&
                        input_h >= 0 && input_h < input_height &&
                        input_w >= 0 && input_w < input_width) {
                        sum += input_n[c_in * input_depth * input_height * input_width +
                                       input_d * input_height * input_width +
                                       input_h * input_width +
                                       input_w];
                    }
                }
            }
        }
    }

    const float block_sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output_n[c_out * output_depth * output_height * output_width + d_out * output_height * output_width +
                 threadIdx.y * output_width + threadIdx.z] = block_sum;
    }
}

torch::Tensor conv_transpose_maxpool_sum_cuda(
    torch::Tensor input,
    int input_channels,
    int output_channels,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    const int N = input.size(0);
    const int input_depth = input.size(2);
    const int input_height = input.size(3);
    const int input_width = input.size(4);

    const int output_depth = (input_depth + 2 * padding_d - kernel_size_d) / stride_d + 1;
    const int output_height = (input_height + 2 * padding_h - kernel_size_h) / stride_h + 1;
    const int output_width = (input_width + 2 * padding_w - kernel_size_w) / stride_w + 1;

    auto output = torch::empty({N, output_channels, output_depth, output_height, output_width}, input.options());

    const dim3 grid(N, output_channels, output_depth);
    const dim3 block(16, output_height, output_width);

    conv_transpose_maxpool_sum_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels, output_channels,
        input_depth, input_height, input_width,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_maxpool_sum_cuda(
    torch::Tensor input,
    int input_channels,
    int output_channels,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
);
"""

# Load the CUDA extension
conv_transpose_maxpool_sum = load_inline(
    name='conv_transpose_maxpool_sum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_maxpool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding

        return conv_transpose_maxpool_sum.conv_transpose_maxpool_sum_cuda(
            x,
            self.conv_transpose.in_channels,
            self.conv_transpose.out_channels,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            padding[0], padding[1], padding[2]
        )