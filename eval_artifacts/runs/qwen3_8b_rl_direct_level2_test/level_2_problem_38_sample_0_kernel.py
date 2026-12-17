import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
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

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

__global__ void softmax_kernel(const float* input, float* output, int B, int C, int D, int H, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = B * C * D * H * W;
    if (idx >= total_elements) return;

    const int b = idx / (C * D * H * W);
    const int remainder = idx % (C * D * H * W);
    const int c = remainder / (D * H * W);
    const int spatial = remainder % (D * H * W);
    const int d = spatial / (H * W);
    const int hw = spatial % (H * W);
    const int h = hw / W;
    const int w = hw % W;

    const int spatial_idx = d * H * W + h * W + w;
    const int input_idx = b * C * D * H * W + c * D * H * W + spatial_idx;
    const float val = input[input_idx];

    const int block_size = blockDim.x;
    const int num_warps = (block_size + WARP_SIZE - 1) / WARP_SIZE;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < W; i += block_size) {
        const int spatial_idx_i = i;
        const int input_idx_i = b * C * D * H * W + c * D * H * W + spatial_idx_i;
        max_val = fmaxf(max_val, input[input_idx_i]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = threadIdx.x; i < W; i += block_size) {
        const int spatial_idx_i = i;
        const int input_idx_i = b * C * D * H * W + c * D * H * W + spatial_idx_i;
        sum += expf(input[input_idx_i] - max_val);
    }
    sum = block_reduce_sum(sum);
    const float log_sum = logf(sum);

    float result = expf(val - max_val - log_sum);
    const int output_idx = b * C * D * H * W + c * D * H * W + spatial_idx;
    output[output_idx] = result;
}

__global__ void scale_kernel(const float* input, const float* scale, float* output, int B, int C, int D, int H, int W) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = B * C * D * H * W;
    if (idx >= total_elements) return;

    const int b = idx / (C * D * H * W);
    const int remainder = idx % (C * D * H * W);
    const int c = remainder / (D * H * W);
    const int spatial = remainder % (D * H * W);
    const int d = spatial / (H * W);
    const int hw = spatial % (H * W);
    const int h = hw / W;
    const int w = hw % W;

    const int input_idx = b * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
    const int scale_idx = c;
    const int output_idx = input_idx;

    output[output_idx] = input[input_idx] * scale[scale_idx];
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    const int num_elements = input.numel();
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    torch::Tensor output = torch::empty_like(input);
    clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, num_elements);
    return output;
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    const int B = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    const int total_elements = B * C * D * H * W;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    torch::Tensor output = torch::empty_like(input);
    softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), B, C, D, H, W);
    return output;
}

torch::Tensor scale_cuda(torch::Tensor input, torch::Tensor scale) {
    const int B = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    const int total_elements = B * C * D * H * W;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;
    torch::Tensor output = torch::empty_like(input);
    scale_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), scale.data_ptr<float>(), output.data_ptr<float>(), B, C, D, H, W);
    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor softmax_cuda(torch::Tensor input);
torch::Tensor scale_cuda(torch::Tensor input, torch::Tensor scale);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['clamp_cuda', 'softmax_cuda', 'scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        x = custom_ops.clamp_cuda(x, self.clamp_min, self.clamp_max)
        x = custom_ops.softmax_cuda(x)
        x = custom_ops.scale_cuda(x, self.scale)
        return x