import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return val;
}

__global__ void fused_kernel(const float* input, float* output, const float* subtract, int N, int C, int D, int H, int W, 
                             int kernel_size, int stride, int padding, int output_padding, 
                             int pool_kernel, int pool_stride, int pool_padding, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int n = idx / (D * H * W);
    int remainder = idx % (D * H * W);
    int d = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int c_in = kernel_size * kernel_size * kernel_size;
    float max_val = -INFINITY;

    for (int k3 = 0; k3 < kernel_size; ++k3) {
        for (int k2 = 0; k2 < kernel_size; ++k2) {
            for (int k1 = 0; k1 < kernel_size; ++k1) {
                int nd_in = n * c_in;
                int c_in_start = k1 * c_in + k2 * c_in + k3 * c_in;
                int d_in_start = d - k1;
                int h_in_start = h - k2;
                int w_in_start = w - k3;

                if (d_in_start >= 0 && d_in_start < D && 
                    h_in_start >= 0 && h_in_start < H && 
                    w_in_start >= 0 && w_in_start < W) {
                    int input_idx = nd_in + c_in_start + d_in_start * H * W + h_in_start * W + w_in_start;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    max_val = block_reduce_max(max_val);
    if (threadIdx.x == 0) {
        output[idx] = fmaxf(0.0f, (max_val - subtract[0]) * (1.0f + tanhf(max_val - subtract[0])));
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract, int kernel_size, int stride, int padding, int output_padding, 
                             int pool_kernel, int pool_stride, int pool_padding) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int total_elements = N * D * H * W;

    auto output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        subtract.const_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding, output_padding,
        pool_kernel, pool_stride, pool_padding,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract, int kernel_size, int stride, int padding, int output_padding, 
                             int pool_kernel, int pool_stride, int pool_padding);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Maintain original parameter structure

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        return fused_ops.fused_ops_cuda(x, self.subtract, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], 
                                        self.conv_transpose.padding[0], self.conv_transpose.output_padding[0], 
                                        self.max_pool.kernel_size[0], self.max_pool.stride[0], self.max_pool.padding[0])