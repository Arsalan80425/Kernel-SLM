import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused batch normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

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

__global__ void fused_batchnorm_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* running_mean,
    float* running_var,
    float eps,
    int C,
    int H,
    int W,
    int total_elements,
    int num_features,
    bool training
) {
    extern __shared__ float sdata[];

    int feature_idx = blockIdx.x;
    int threads_per_block = blockDim.x;

    if (feature_idx >= num_features) return;

    int tid = threadIdx.x;
    int total_elements_per_feature = total_elements / num_features;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < total_elements_per_feature; i += threads_per_block) {
        float val = input[i * num_features + feature_idx];
        sum += val;
        sum_sq += val * val;
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    float mean = sum / total_elements_per_feature;
    float variance = (sum_sq / total_elements_per_feature) - (mean * mean);

    if (training) {
        atomicAdd(running_mean + feature_idx, mean);
        atomicAdd(running_var + feature_idx, variance);
    }

    float inv_std = rsqrtf(variance + eps);

    float weight_val = weight[feature_idx];
    float bias_val = bias[feature_idx];

    for (int i = tid; i < total_elements_per_feature; i += threads_per_block) {
        int idx = i * num_features + feature_idx;
        float normalized = (input[idx] - mean) * inv_std;
        output[idx] = normalized * weight_val + bias_val;
    }
}

torch::Tensor fused_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    bool training
) {
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = input.numel() / C;

    torch::Tensor output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = C;

    size_t shared_mem_size = (block_size / WARP_SIZE + 1) * sizeof(float) * WARP_SIZE;

    fused_batchnorm_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        C,
        H,
        W,
        total_elements,
        C,
        training
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps, bool training);
"""

# Compile and load the CUDA extension
fused_bn = load_inline(
    name='fused_bn',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_batchnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_bn.fused_batchnorm_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.bn.training
        )