import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for GroupNorm
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, mask);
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }

    return val;
}

__global__ void group_norm_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int num_groups,
    int C,
    int H,
    int W,
    int total_elements_per_group,
    float eps,
    int num_elements_per_group
) {
    int group = blockIdx.x;
    int group_start_c = (group * C) / num_groups;
    int group_end_c = ((group + 1) * C) / num_groups;

    float sum = 0.0f;
    for (int c = group_start_c; c < group_end_c; ++c) {
        for (int h = threadIdx.y; h < H; h += blockDim.y) {
            for (int w = threadIdx.z; w < W; w += blockDim.z) {
                int idx = ((group_start_c + c) * H + h) * W + w;
                sum += input[idx];
            }
        }
    }

    float mean = block_reduce_sum(sum) / num_elements_per_group;
    float sum_sq = 0.0f;
    for (int c = group_start_c; c < group_end_c; ++c) {
        for (int h = threadIdx.y; h < H; h += blockDim.y) {
            for (int w = threadIdx.z; w < W; w += blockDim.z) {
                int idx = ((group_start_c + c) * H + h) * W + w;
                sum_sq += (input[idx] - mean) * (input[idx] - mean);
            }
        }
    }
    float inv_std = rsqrtf(block_reduce_sum(sum_sq) / num_elements_per_group + eps);

    for (int c = group_start_c; c < group_end_c; ++c) {
        for (int h = threadIdx.y; h < H; h += blockDim.y) {
            for (int w = threadIdx.z; w < W; w += blockDim.z) {
                int idx = ((group_start_c + c) * H + h) * W + w;
                float normalized = (input[idx] - mean) * inv_std;
                output[idx] = gamma[c] * normalized + beta[c];
            }
        }
    }
}

torch::Tensor group_norm_cuda(
    torch::Tensor input,
    int num_groups,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps
) {
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements_per_group = C / num_groups;
    int num_elements_per_group = H * W;

    auto output = torch::empty_like(input);
    dim3 grid(num_groups);
    dim3 block(32, H, W);

    group_norm_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        num_groups,
        C,
        H,
        W,
        total_elements_per_group,
        eps,
        num_elements_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
group_norm = load_inline(
    name='group_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return group_norm.group_norm_cuda(
            x,
            self.gn.num_groups,
            self.gn.weight,
            self.gn.bias,
            self.gn.eps
        )