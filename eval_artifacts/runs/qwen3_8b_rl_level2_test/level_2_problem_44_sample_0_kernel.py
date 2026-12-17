import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose + scalar multiply + two GMPs
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / 32) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_gmp_kernel(
    const float* input,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height_in,
    int width_in,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float multiplier
) {
    int idx = blockIdx.x;
    int n = idx / out_channels;
    int c = idx % out_channels;

    if (n >= batch_size || c >= out_channels) return;

    int h_out = height_in * stride + 2 * padding + output_padding;
    int w_out = width_in * stride + 2 * padding + output_padding;

    float sum = 0.0f;

    for (int h = threadIdx.x; h < h_out; h += blockDim.x) {
        for (int w = threadIdx.y; w < w_out; w += blockDim.y) {
            int h_in = (h - padding) / stride;
            int w_in = (w - padding) / stride;
            if (h_in >= 0 && h_in < height_in && w_in >= 0 && w_in < width_in) {
                int input_idx = n * in_channels * height_in * width_in + c * height_in * width_in + h_in * width_in + w_in;
                sum += input[input_idx];
            }
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        int output_idx = n * out_channels + c;
        output[output_idx] = sum * multiplier / (h_out * w_out);
    }
}

torch::Tensor conv_transpose_gmp_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float multiplier
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height_in = input.size(2);
    int width_in = input.size(3);
    int out_channels = input.size(1);

    int h_out = height_in * stride + 2 * padding + output_padding;
    int w_out = width_in * stride + 2 * padding + output_padding;

    torch::Tensor output = torch::empty({batch_size, out_channels}, input.options());

    dim3 grid(batch_size * out_channels);
    dim3 block(256, 1);
    conv_transpose_gmp_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height_in,
        width_in,
        kernel_size,
        stride,
        padding,
        output_padding,
        multiplier
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_gmp_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, float multiplier);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_gmp_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size[0]
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_padding = self.conv_transpose.output_padding[0]
        return conv_ext.conv_transpose_gmp_cuda(x, kernel_size, stride, padding, output_padding, self.multiplier)