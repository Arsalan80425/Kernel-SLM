import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, subtraction, and Mish activation
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_conv_sub_mish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int input_channels,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int batch_size,
    int channels_out,
    int spatial_out,
    int spatial_in,
    int kernel_area,
    float subtract1,
    float subtract2
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * channels_out * output_h * output_w) return;

    int b = index / (channels_out * output_h * output_w);
    int c_out = (index / (output_h * output_w)) % channels_out;
    int h = (index / output_w) % output_h;
    int w = index % output_w;

    int start_h = h * stride_h;
    int start_w = w * stride_w;

    float sum = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        int input_h_idx = start_h + kh;
        if (input_h_idx >= input_h) break;

        for (int kw = 0; kw < kernel_w; ++kw) {
            int input_w_idx = start_w + kw;
            if (input_w_idx >= input_w) break;

            int input_idx = b * input_channels * input_h * input_w +
                            (input_h_idx * input_w + input_w_idx) * input_channels +
                            input_h_idx * input_w * input_channels + input_w_idx;
            sum += input[input_idx];
        }
    }

    float max_val = block_reduce_max(sum);
    float sum_exp = block_reduce_sum(expf(max_val - sum));
    float log_sum_exp = logf(sum_exp) + max_val;

    float val = log_sum_exp - subtract1 - subtract2;
    float softplus = log1pf(expf(val));
    float tanh_val = tanhf(softplus);
    val = val * tanh_val;

    int output_idx = b * channels_out * output_h * output_w +
                     c_out * output_h * output_w +
                     h * output_w +
                     w;
    output[output_idx] = val;
}

torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    float subtract1,
    float subtract2
) {
    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h - kernel_h) / stride_h + 1;
    int output_w = (input_w - kernel_w) / stride_w + 1;
    int channels_out = weight.size(0);

    int num_blocks = (batch_size * channels_out * output_h * output_w + 255) / 256;
    fused_conv_sub_mish_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels,
        channels_out,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        input_h,
        input_w,
        output_h,
        output_w,
        batch_size,
        channels_out,
        output_w,
        input_w,
        kernel_h * kernel_w,
        subtract1,
        subtract2
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_sub_mish_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int64_t kernel_h,
    int64_t kernel_w,
    int64_t stride_h,
    int64_t stride_w,
    float subtract1,
    float subtract2
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_sub_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        return fused_ops.fused_conv_sub_mish_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.subtract_value_1,
            self.subtract_value_2
        )