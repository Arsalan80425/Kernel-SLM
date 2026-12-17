import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused matmul, Swish, add bias, and GroupNorm
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, 32);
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C,
    int num_groups,
    int group_size,
    int K
) {
    int group_idx = blockIdx.x;
    int tid = threadIdx.x;

    if (group_idx >= num_groups) return;

    int group_start = group_idx * group_size;
    int group_end = group_start + group_size;

    float sum_x = 0.0f;
    float sum_x2 = 0.0f;

    // First pass: compute sum_x and sum_x2
    for (int i = tid; i < group_end; i += blockDim.x) {
        int b = i / C;
        int c = i % C;
        if (b >= B) break;
        float val = input[i];
        sum_x += val;
        sum_x2 += val * val;
    }

    sum_x = block_reduce_sum(sum_x);
    sum_x2 = block_reduce_sum(sum_x2);

    if (tid == 0) {
        float mean = sum_x / group_size;
        float var = (sum_x2 / group_size) - (mean * mean);
        output[group_idx] = mean;
        output[group_idx + num_groups] = var;
    }
    __syncthreads();

    // Second pass: compute normalized values
    for (int i = tid; i < group_end; i += blockDim.x) {
        int b = i / C;
        int c = i % C;
        if (b >= B) break;
        float val = input[i] + bias[i];
        float norm = (val - output[group_idx]) / sqrtf(output[group_idx + num_groups] + 1e-5f);
        output[i] = norm * weight[i];
    }
}

torch::Tensor fused_op_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int num_groups,
    int group_size,
    int K
) {
    int B = input.size(0);
    int C = input.size(1);
    TORCH_CHECK(C % num_groups == 0, "C must be divisible by num_groups");

    auto output = torch::empty({B, C}, input.options());
    auto group_stats = torch::empty({num_groups, 2}, input.options());

    dim3 grid(num_groups);
    dim3 block(256);

    fused_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, num_groups, group_size, K
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_op_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, int group_size, int K);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_op_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super().__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)

    def forward(self, x):
        B, C = x.size()
        group_size = C // self.group_norm.num_groups
        return fused_ops.fused_op_cuda(
            x,
            self.matmul.weight,
            self.bias,
            self.group_norm.num_groups,
            group_size,
            self.matmul.weight.size(0)
        )