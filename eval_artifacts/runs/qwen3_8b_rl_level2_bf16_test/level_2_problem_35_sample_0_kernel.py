import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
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

__global__ void fused_ops_kernel(const float* input, float* output, int N, float subtract_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = input[idx] - subtract_value;
    float hardswish = val * fminf(fmaxf(val + 3.0f, 0.0f), 6.0f) / 6.0f;
    output[idx] = hardswish;
}

__global__ void fused_ops_kernel_mish(const float* input, float* output, int N, float subtract_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float val = input[idx] - subtract_value;
    float hardswish = val * fminf(fmaxf(val + 3.0f, 0.0f), 6.0f) / 6.0f;
    float mish = hardswish * tanhf(fminf(fmaxf(hardswish + 3.0f, 0.0f), 6.0f) / 6.0f);
    output[idx] = mish;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value, bool with_mish) {
    torch::Tensor output = torch::empty_like(input);
    int N = input.numel();
    const int block_size = 256;
    int num_blocks = (N + block_size - 1) / block_size;
    
    if (with_mish) {
        fused_ops_kernel_mish<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, subtract_value);
    } else {
        fused_ops_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, subtract_value);
    }
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract_value, bool with_mish);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_ops_cuda(x, self.subtract_value, False)
        x = self.pool(x)
        x = fused_ops.fused_ops_cuda(x, 0.0f, True)
        return x