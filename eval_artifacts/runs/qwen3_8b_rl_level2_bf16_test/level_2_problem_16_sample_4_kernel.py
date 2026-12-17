import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d + Mish + Add + Hardtanh + Scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask /= 2) {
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
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void conv_transpose_mish_add_hardtanh_scale_kernel(
    const float* input, float* output,
    int input_channels, int input_height, int input_width,
    int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding,
    float add_value, float scale
) {
    const int tile_h = (output_height + 31) / 32;
    const int tile_w = (output_width + 31) / 32;
    const int tile_idx = blockIdx.x;
    const int tile_h_start = (tile_idx / tile_w) * 32;
    const int tile_w_start = (tile_idx % tile_w) * 32;

    const int num_elements = 32 * 32;
    float sum = 0.0f;
    float max_val = -INFINITY;

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        const int h = tile_h_start + i / 32;
        const int w = tile_w_start + i % 32;
        if (h >= output_height || w >= output_width) break;

        const int input_h_start = h * stride - padding;
        const int input_w_start = w * stride - padding;
        const int input_h_end = input_h_start + kernel_size;
        const int input_w_end = input_w_start + kernel_size;

        float local_sum = 0.0f;
        for (int kh = 0; kh < kernel_size; ++kh) {
            const int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                const int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;
                const int idx = (input_h * input_width + input_w) * input_channels;
                local_sum += input[idx * output_channels + threadIdx.y];
            }
        }

        sum += local_sum;
        max_val = fmaxf(max_val, local_sum);
    }

    sum = block_reduce_sum(sum);
    max_val = block_reduce_max(max_val);

    if (threadIdx.x == 0) {
        const float mean = sum / num_elements;
        const float variance = (sum * sum / num_elements) - (mean * mean);
        const float inv_std = rsqrtf(variance + 1e-5);
        const float scale_factor = 1.0f / (scale * inv_std);
    }

    const float mean = sum / num_elements;
    const float variance = (sum * sum / num_elements) - (mean * mean);
    const float inv_std = rsqrtf(variance + 1e-5);
    const float scale_factor = 1.0f / (scale * inv_std);

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        const int h = tile_h_start + i / 32;
        const int w = tile_w_start + i % 32;
        if (h >= output_height || w >= output_width) break;

        const int input_h_start = h * stride - padding;
        const int input_w_start = w * stride - padding;
        const int input_h_end = input_h_start + kernel_size;
        const int input_w_end = input_w_start + kernel_size;

        float local_sum = 0.0f;
        for (int kh = 0; kh < kernel_size; ++kh) {
            const int input_h = input_h_start + kh;
            if (input_h < 0 || input_h >= input_height) continue;
            for (int kw = 0; kw < kernel_size; ++kw) {
                const int input_w = input_w_start + kw;
                if (input_w < 0 || input_w >= input_width) continue;
                const int idx = (input_h * input_width + input_w) * input_channels;
                local_sum += input[idx * output_channels + threadIdx.y];
            }
        }

        float val = (local_sum - mean) * inv_std * scale_factor + add_value;
        val = fminf(fmaxf(val, -1.0f), 1.0f);
        output[(h * output_width + w) * output_channels + threadIdx.y] = val;
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, 
    int input_channels, int input_height, int input_width,
    int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding,
    float add_value, float scale
) {
    torch::Tensor output = torch::empty({input.size(0), output_channels, output_height, output_width}, input.options());
    const int tile_h = (output_height + 31) / 32;
    const int tile_w = (output_width + 31) / 32;
    const int grid_size = tile_h * tile_w;
    const int block_size = 256;

    conv_transpose_mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels, input_height, input_width,
        output_channels, output_height, output_width,
        kernel_size, stride, padding, output_padding,
        add_value, scale
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, 
    int input_channels, int input_height, int input_width,
    int output_channels, int output_height, int output_width,
    int kernel_size, int stride, int padding, int output_padding,
    float add_value, float scale
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, 
            self.conv_transpose.in_channels, self.conv_transpose.in_channels, x.size(2), 
            self.conv_transpose.out_channels, x.size(2) * self.conv_transpose.stride[0] - self.conv_transpose.padding[0] + self.conv_transpose.output_padding[0], 
            x.size(3) * self.conv_transpose.stride[1] - self.conv_transpose.padding[1] + self.conv_transpose.output_padding[1],
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.output_padding[0],
            self.add_value, self.scale
        )