import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + Min + Softmax
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    val = warp_reduce_min(val);
    return val;
}

__global__ void fused_min_softmax_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int kernel_size) {
    int n = blockIdx.x;
    int c = blockIdx.y;

    int input_offset = n * C * D * H * W + c * D * H * W;
    float min_val = INFINITY;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int input_idx = input_offset + d * H * W;
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = input_idx + h * W + w;
                min_val = fminf(min_val, input[idx]);
            }
        }
    }

    min_val = block_reduce_min(min_val);

    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int input_idx = input_offset + d * H * W;
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = input_idx + h * W + w;
                sum += expf(input[idx] - min_val);
            }
        }
    }

    sum = block_reduce_sum(sum);

    float inv_sum = 1.0f / sum;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int input_idx = input_offset + d * H * W;
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int idx = input_idx + h * W + w;
                output[n * C * H * W + c * H * W + h * W + w] = expf(input[idx] - min_val) * inv_sum;
            }
        }
    }
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(dim);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty({N, C, H, W}, input.options());

    int block_size = 256;
    int grid_size = N * C;

    fused_min_softmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W, dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_min_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim

    def forward(self, x):
        x = self.conv(x)
        return fused_ops.fused_min_softmax_cuda(x, self.dim)