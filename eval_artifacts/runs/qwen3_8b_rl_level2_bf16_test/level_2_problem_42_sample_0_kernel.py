import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.f);
    return v;
}

__global__ void fused_lse_sum_kernel(const float* input, float* output, int C) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;
    
    float sum_exp = 0.f;
    for (int c = tid; c < C; c += blockDim.x) {
        float val = input[batch_idx * C + c];
        sum_exp += expf(val);
    }
    
    sum_exp = block_reduce_sum(sum_exp);
    
    if (tid == 0) {
        output[batch_idx] = sum_exp * 10.f;
    }
}

torch::Tensor fused_lse_sum_cuda(torch::Tensor input) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    int N = input.size(0);
    int C = input.size(1);
    torch::Tensor output = torch::empty({N}, input.options());
    const int block_size = std::min(C, 256);
    fused_lse_sum_kernel<<<N, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        C
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_lse_sum_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_lse_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = torch.mean(x, dim=(2, 3), keepdim=True)
        x = x + self.bias
        return fused_ops.fused_lse_sum_cuda(x)