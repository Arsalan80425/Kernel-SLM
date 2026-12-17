import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernels for Conv3D + HardSwish + GroupNorm + Mean Pooling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

    val = (threadIdx.x < (blockDim.x / WARP_SIZE)) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_kernel(const float* input, float* output, int C, int D, int H, int W, int G, int B) {
    int batch_idx = blockIdx.x / G;
    int group_idx = blockIdx.x % G;
    int channels_per_group = C / G;

    int tid = threadIdx.x;
    int spatial_stride = blockDim.x / WARP_SIZE;

    float sum = 0.0f;

    for (int spatial = tid; spatial < D*H*W; spatial += blockDim.x) {
        int d = spatial / (H*W);
        int hw = spatial % (H*W);
        int h = hw / W;
        int w = hw % W;

        int c_start = group_idx * channels_per_group;
        int c = c_start + (spatial_stride * tid) % channels_per_group;

        float val = input[batch_idx * C * D * H * W + c * D * H * W + d * H * W + h * W + w];

        val = val + 3.0f;
        val = val * fminf(fmaxf(val / 6.0f, 0.0f), 1.0f);
        val = val + 3.0f;
        val = val * fminf(fmaxf(val / 6.0f, 0.0f), 1.0f);

        float mean = atomicAdd(&group_norm_sum[group_idx], val);
        float var = atomicAdd(&group_norm_sq_sum[group_idx], val * val);
    }

    float sum = block_reduce_sum(sum);
    output[batch_idx * C + group_idx] = sum / (D * H * W);
}

torch::Tensor fused_op(torch::Tensor input, int C, int D, int H, int W, int G, int B) {
    auto output = torch::zeros({B, G}, input.options());
    const int num_blocks = B * G;
    const int block_size = 256;

    fused_kernel<<<num_blocks, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        C, D, H, W, G, B
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op(torch::Tensor input, int C, int D, int H, int W, int G, int B);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        C = self.conv.out_channels
        D = x.size(2)
        H = x.size(3)
        W = x.size(4)
        G = self.group_norm.num_groups
        B = x.size(0)
        return fused_ops.fused_op(x, C, D, H, W, G, B)