import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused GroupNorm
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.f;
    return warp_reduce_sum(val);
}

__global__ void groupnorm_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    int N, int C, int H, int W,
    int G, float eps
) {
    const int group_idx = blockIdx.x;
    const int group_start = group_idx * C / G;
    const int group_end = (group_idx + 1) * C / G;
    const int group_channels = group_end - group_start;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // First pass: compute sum and sum_sq
    for (int idx = threadIdx.x; idx < group_channels * H * W; idx += blockDim.x) {
        const int c = group_start + (idx / (H * W));
        const int hw = idx % (H * W);
        const int h = hw / W;
        const int w = hw % W;
        const int input_idx = N * C * H * W + c * H * W + h * W + w;
        const float val = input[input_idx];
        sum += val;
        sum_sq += val * val;
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    const float mean = sum / (group_channels * H * W);
    const float variance = (sum_sq / (group_channels * H * W)) - (mean * mean);

    // Second pass: normalize and apply affine
    for (int idx = threadIdx.x; idx < group_channels * H * W; idx += blockDim.x) {
        const int c = group_start + (idx / (H * W));
        const int hw = idx % (H * W);
        const int h = hw / W;
        const int w = hw % W;
        const int input_idx = N * C * H * W + c * H * W + h * W + w;
        const float val = input[input_idx];
        const float normalized = (val - mean) / sqrtf(variance + eps);
        const float gamma_val = gamma[c];
        const float beta_val = beta[c];
        output[input_idx] = normalized * gamma_val + beta_val;
    }
}

torch::Tensor groupnorm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
    int num_groups, float eps
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    torch::Tensor output = torch::empty_like(input);
    const int grid_size = num_groups;
    const int block_size = 256;

    groupnorm_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, H, W,
        num_groups, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
groupnorm_extension = load_inline(
    name='groupnorm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super().__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return groupnorm_extension.groupnorm_cuda(
            x, self.gn.weight, self.gn.bias, self.gn.num_groups, self.gn.eps
        )