import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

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

__global__ void fused_kernel(const float* input, const float* subtract, float* output,
                             int N, int C, int D, int H, int W) {
    const int batch = blockIdx.x;
    const int tid = threadIdx.x;

    float max_val = -INFINITY;
    for (int d = tid; d < D; d += blockDim.x) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                const int idx = batch * C * D * H * W + tid * D * H * W + d * H * W + h * W + w;
                max_val = fmaxf(max_val, input[idx]);
            }
        }
    }

    max_val = block_reduce_max(max_val);

    for (int d = tid; d < D; d += blockDim.x) {
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                const int idx = batch * C * D * H * W + tid * D * H * W + d * H * W + h * W + w;
                const float val = input[idx] - subtract[tid];
                output[idx] = val * sigmoid(val);
            }
        }
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int grid_size = N;

    fused_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        subtract.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor subtract);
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
        self.subtract = nn.Parameter(torch.randn(out_channels))  # Maintain parameter for state dict compatibility

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        x = fused_ops.fused_ops_cuda(x, self.subtract)
        return x