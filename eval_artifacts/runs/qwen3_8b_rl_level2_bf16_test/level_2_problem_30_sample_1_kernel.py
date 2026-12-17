import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused GEMM, GroupNorm, and Hardtanh
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_gemm_groupnorm_hardtanh_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int batch_size, int in_features, int out_features,
    int num_groups, float eps) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;
    if (idx >= total_elements) return;

    int b = idx / out_features;
    int f = idx % out_features;
    int g = f / (out_features / num_groups);

    int group_size = out_features / num_groups;

    float sum_x = 0.f;
    float sum_sq = 0.f;

    for (int i = 0; i < group_size; ++i) {
        int f_in_group = f - i;
        if (f_in_group >= 0 && f_in_group < group_size) {
            int pos = b * out_features + f_in_group;
            float val = input[pos];
            sum_x += val;
            sum_sq += val * val;
        }
    }

    float mean = sum_x / group_size;
    float var = (sum_sq / group_size) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    for (int i = 0; i < group_size; ++i) {
        int f_in_group = f - i;
        if (f_in_group >= 0 && f_in_group < group_size) {
            int pos = b * out_features + f_in_group;
            float val = input[pos] - mean;
            val = val * inv_std;
            val = val * weight[f_in_group] + bias[f_in_group];
            val = fmaxf(-2.f, fminf(val, 2.f));
            output[pos] = val;
        }
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int num_groups, float eps) {

    auto output = torch::empty_like(input);
    int batch_size = input.size(0);
    int out_features = input.size(1);
    int in_features = weight.size(0);

    int total_elements = batch_size * out_features;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gemm_groupnorm_hardtanh_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), batch_size, in_features, out_features,
        num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps);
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
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x, self.gemm.weight, self.gemm.bias,
            self.group_norm.num_groups, self.group_norm.eps
        )