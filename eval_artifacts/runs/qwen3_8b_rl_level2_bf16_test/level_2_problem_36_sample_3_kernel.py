import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + min + sum + GELU + bias
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    if (wid == 0) {
        val = warp_reduce_min(val);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_kernel(
    const float* input,
    int batch_size,
    int in_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w,
    int out_channels,
    const float* bias,
    float* output,
    int out_h,
    int out_w,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int batch = idx / (out_channels * out_h * out_w);
    int remainder = idx % (out_channels * out_h * out_w);
    int c_out = remainder / (out_h * out_w);
    remainder %= (out_h * out_w);
    int h_out = remainder / out_w;
    int w_out = remainder % out_w;

    // ConvTranspose2d computation
    float sum_val = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int h_in_start = h_out * stride_h - padding_h - c_in * kernel_h;
        int w_in_start = w_out * stride_w - padding_w - c_in * kernel_w;

        if (h_in_start >= 0 && h_in_start < height && 
            w_in_start >= 0 && w_in_start < width) {
            int h_in_end = h_in_start + kernel_h;
            int w_in_end = w_in_start + kernel_w;
            float val = 0.0f;
            for (int h_in = h_in_start; h_in < h_in_end; ++h_in) {
                for (int w_in = w_in_start; w_in < w_in_end; ++w_in) {
                    val += input[batch * in_channels * height * width + 
                               c_in * height * width + 
                               h_in * width + 
                               w_in];
                }
            }
            val /= (kernel_h * kernel_w);
            sum_val += val;
        }
    }

    // Min reduction
    float min_val = sum_val;
    min_val = block_reduce_min(min_val);

    // Sum reduction
    float sum_min = min_val;
    sum_min = block_reduce_sum(sum_min);

    // GELU computation
    float gelu = 0.5f * sum_min * (1.0f + tanhf(0.7978845608f * (sum_min + 0.044715f * sum_min * sum_min * sum_min)));

    // Add bias
    output[idx] = gelu + bias[0];
}

torch::Tensor fused_op_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, 
                           int padding_h, int padding_w, int output_padding_h, int output_padding_w,
                           int out_channels, torch::Tensor bias) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    int out_h = (height + 2 * padding_h - output_padding_h) / stride_h;
    int out_w = (width + 2 * padding_w - output_padding_w) / stride_w;

    auto output = torch::empty({batch_size, out_channels, out_h, out_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        batch_size,
        in_channels,
        height,
        width,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w,
        out_channels,
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        out_h,
        out_w,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, 
                           int padding_h, int padding_w, int output_padding_h, int output_padding_w,
                           int out_channels, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        return fused_ops.fused_op_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.output_padding[0],
            self.conv_transpose.output_padding[1],
            self.conv_transpose.out_channels,
            self.bias
        )