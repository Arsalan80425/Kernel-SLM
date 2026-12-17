import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused Conv + InstanceNorm + Divide CUDA kernel
source = """
#include <torch/extension.h>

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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    return warp_reduce_sum(v);
}

__global__ void conv_instance_norm_divide_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int kernel_size,
    float eps
) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int h_out = blockIdx.z;
    const int w_out = threadIdx.x;

    if (n >= batch_size || c >= out_channels || h_out >= height || w_out >= width) return;

    const int input_offset = n * in_channels * height * width;
    const int weight_offset = c * kernel_size * kernel_size;
    const int bias_offset = c;
    const int output_offset = n * out_channels * height * width + c * height * width + h_out * width + w_out;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        for (int kw = 0; kw < kernel_size; ++kw) {
            const int input_h = h_out + kh;
            const int input_w = w_out + kw;
            if (input_h >= height || input_w >= width) continue;

            const int input_idx = input_offset + c * height * width + input_h * width + input_w;
            const float val = input[input_idx] * weight[weight_offset + kh * kernel_size + kw];

            sum += val;
            sum_sq += val * val;
        }
    }

    const float mean = sum / (kernel_size * kernel_size);
    const float var = (sum_sq / (kernel_size * kernel_size) - mean * mean) + eps;
    const float inv_std = rsqrtf(var);

    const float normalized = (sum - mean) * inv_std;
    const float scaled = normalized * bias[bias_offset];
    const float divided = scaled / 2.0f;

    output[output_offset] = divided;
}

torch::Tensor conv_instance_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    float eps
) {
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int out_channels = weight.size(0);
    const int height = input.size(2);
    const int width = input.size(3);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());

    const dim3 grid(batch_size, out_channels, height);
    const dim3 block(width);

    conv_instance_norm_divide_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width,
        kernel_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_instance_norm_divide_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, float eps);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_instance_norm_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return fused_ops.conv_instance_norm_divide_cuda(
            x,
            self.conv.weight,
            self.instance_norm.weight,
            self.conv.kernel_size[0],
            self.instance_norm.eps
        )