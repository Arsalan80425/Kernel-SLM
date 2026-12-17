import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused linear + scaling + clamping + logsumexp + Mish
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_kernel(const float* x, const float* weight, const float* bias, float scale, float clamp_min, float clamp_max, int input_size, int hidden_size, float* output) {
    const int batch_idx = blockIdx.x;
    if (batch_idx >= hidden_size) return;

    const float* row_x = x + batch_idx * input_size;
    const float* weight_row = weight + batch_idx * input_size;

    float sum = 0.f;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        sum += row_x[i] * weight_row[i];
    }
    sum += bias[batch_idx];
    sum *= scale;
    sum += sum;
    sum = fmaxf(clamp_min, fminf(sum, clamp_max));

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        max_val = fmaxf(max_val, row_x[i] * weight_row[i] + bias[batch_idx]);
    }
    max_val = fmaxf(max_val, 0.f);
    sum = logf(block_reduce_sum(expf(max_val))) + max_val;

    const float cdf = 1.f / (1.f + expf(-sum));
    const float tanh_val = tanhf(cdf * (expf(sum) - 1.f));
    output[batch_idx] = sum * tanh_val;
}

torch::Tensor fused_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scale, float clamp_min, float clamp_max) {
    const int batch_size = x.size(0);
    const int input_size = x.size(1);
    const int hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, x.options());
    const int block_size = 256;
    const int grid_size = batch_size;

    fused_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale,
        clamp_min,
        clamp_max,
        input_size,
        hidden_size,
        output.data_ptr<float>()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_cuda(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, float scale, float clamp_min, float clamp_max);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super().__init__()
        self.matmul = nn.Linear(input_size, hidden_size)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        return fused_ops.fused_cuda(x, self.matmul.weight, self.matmul.bias, self.scale_factor, self.clamp_min, self.clamp_max)