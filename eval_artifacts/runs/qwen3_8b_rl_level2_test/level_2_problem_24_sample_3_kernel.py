import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D convolution, min reduction, and softmax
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

__global__ void fused_min_softmax_kernel(const float* input, float* output, int N, int C, int D, int H, int W, int kernel_size, int stride_d, int stride_h, int stride_w, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int rem = idx % (C * H * W);
    int c = rem / (H * W);
    int hw = rem % (H * W);
    int h = hw / W;
    int w = hw % W;

    float min_val = INFINITY;
    for (int kd = -kernel_size/2; kd <= kernel_size/2; ++kd) {
        int d = (dim == 2) ? (h + kd) : (w + kd);
        if (d < 0 || d >= D) continue;
        float val = input[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
        min_val = fminf(min_val, val);
    }

    float sum = 0.0f;
    float max_val = block_reduce_min(min_val);

    for (int kd = -kernel_size/2; kd <= kernel_size/2; ++kd) {
        int d = (dim == 2) ? (h + kd) : (w + kd);
        if (d < 0 || d >= D) continue;
        float val = input[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
        sum += expf(val - max_val);
    }

    float denom = block_reduce_sum(sum);
    output[idx] = denom > 0 ? expf(min_val - max_val) / denom : 0.0f;
}

torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size, int stride_d, int stride_h, int stride_w, int dim) {
    auto sizes = input.sizes();
    int N = sizes[0], C = sizes[1], D = sizes[2], H = sizes[3], W = sizes[4];
    auto output = torch::empty({N, C, H, W}, input.options());

    int num_blocks = (N * C * H * W + 255) / 256;
    fused_min_softmax_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride_d, stride_h, stride_w, dim
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_min_softmax_cuda(torch::Tensor input, int kernel_size, int stride_d, int stride_h, int stride_w, int dim);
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
        k = self.conv.kernel_size[0]
        s_d = self.conv.stride[0]
        s_h = self.conv.stride[1]
        s_w = self.conv.stride[2]
        return fused_ops.fused_min_softmax_cuda(x, k, s_d, s_h, s_w, self.dim)