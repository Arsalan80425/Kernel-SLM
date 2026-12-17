import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv transpose + softmax + bias + scaling + sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void conv_transpose_softmax_bias_scale_sigmoid_kernel(
    const float* input, float* output,
    const float* bias, float scaling_factor,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int output_pad_h, int output_pad_w,
    int total_output_elements
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_output_elements) return;

    // Calculate spatial indices
    const int h_out = idx / W_out;
    const int w_out = idx % W_out;
    const int c_out = h_out / H_out;
    const int h_in = (h_out * stride_h - pad_h) / kernel_h;
    const int w_in = (w_out * stride_w - pad_w) / kernel_w;
    const int n = idx / (H_out * W_out);

    // Calculate input window indices
    const int h_start = h_in;
    const int w_start = w_in;
    const int h_end = h_start + kernel_h;
    const int w_end = w_start + kernel_w;

    // Compute softmax max
    float max_val = -INFINITY;
    for (int c = c_out - kernel_h; c <= c_out + kernel_w; ++c) {
        if (c >= 0 && c < C_in && h_start >= 0 && h_start < H_in && w_start >= 0 && w_start < W_in) {
            const int input_idx = n * C_in * H_in * W_in +
                                  c * H_in * W_in +
                                  h_start * W_in +
                                  w_start;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    max_val = block_reduce_max(max_val);

    // Compute sum for softmax denominator
    float sum = 0.0f;
    for (int c = c_out - kernel_h; c <= c_out + kernel_w; ++c) {
        if (c >= 0 && c < C_in && h_start >= 0 && h_start < H_in && w_start >= 0 && w_start < W_in) {
            const int input_idx = n * C_in * H_in * W_in +
                                  c * H_in * W_in +
                                  h_start * W_in +
                                  w_start;
            sum += expf(input[input_idx] - max_val);
        }
    }
    sum = block_reduce_sum(sum);
    const float softmax_val = expf(input[idx] - max_val) / sum;

    // Apply bias, scaling, and sigmoid
    const int bias_idx = c_out * H_out * W_out + h_out * W_out + w_out;
    output[idx] = torch::sigmoid(softmax_val * scaling_factor + bias[bias_idx]);
}

torch::Tensor conv_transpose_softmax_bias_scale_sigmoid_cuda(
    torch::Tensor input, torch::Tensor bias, float scaling_factor,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int output_pad_h, int output_pad_w
) {
    // Get output dimensions
    const int C_in = input.size(1);
    const int H_in = input.size(2);
    const int W_in = input.size(3);
    const int N = input.size(0);
    const int C_out = bias.size(0);
    const int H_out = (H_in * stride_h - pad_h + kernel_h - output_pad_h) / stride_h;
    const int W_out = (W_in * stride_w - pad_w + kernel_w - output_pad_w) / stride_w;
    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int total_elements = N * H_out * W_out;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_softmax_bias_scale_sigmoid_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        pad_h, pad_w,
        output_pad_h, output_pad_w,
        total_elements * C_out * H_out * W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_bias_scale_sigmoid_cuda(
    torch::Tensor input, torch::Tensor bias, float scaling_factor,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int pad_h, int pad_w, int output_pad_h, int output_pad_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_softmax_bias_scale_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return conv_ext.conv_transpose_softmax_bias_scale_sigmoid_cuda(
            x, self.bias, self.scaling_factor,
            self.conv_transpose.kernel_size[0], self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0], self.conv_transpose.stride[1],
            self.conv_transpose.padding[0], self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0], self.conv_transpose.output_padding[1]
        )