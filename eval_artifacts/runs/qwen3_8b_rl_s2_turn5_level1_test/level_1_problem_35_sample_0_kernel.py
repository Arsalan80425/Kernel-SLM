import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized GroupNorm CUDA kernel with parallel reduction
source = """
#include <torch/extension.h>

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void group_norm_kernel(const float* input, float* output, int num_groups, int num_channels, int size_per_group) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= input->numel()) return;

    // Calculate group and channel indices
    const int c = (idx / size_per_group) % num_channels;
    const int g = (idx / size_per_group) / num_channels;
    const int s = idx % size_per_group;

    // Calculate group start and end indices
    const int group_start = g * num_channels * size_per_group + c * size_per_group + s;
    const int group_end = group_start + num_channels * size_per_group;

    // Each thread processes a subset of elements in the group
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < num_channels * size_per_group; i += blockDim.x) {
        const int element_idx = group_start + i;
        if (element_idx < input->numel()) {
            sum += input[element_idx];
            sum_sq += input[element_idx] * input[element_idx];
        }
    }

    // Warp-level reduction for sum and sum_sq
    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    // Block-level reduction for sum and sum_sq
    __shared__ float s_sum[32];
    __shared__ float s_sum_sq[32];
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;

    if (lane_id == 0) {
        s_sum[warp_id] = sum;
        s_sum_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    sum = (lane_id < blockDim.x / 32) ? s_sum[lane_id] : 0.0f;
    sum_sq = (lane_id < blockDim.x / 32) ? s_sum_sq[lane_id] : 0.0f;

    sum = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);

    if (lane_id == 0) {
        const float mean = sum / (num_channels * size_per_group);
        const float var = sum_sq / (num_channels * size_per_group) - mean * mean;
        const float inv_std = rsqrtf(var + 1e-5f);
        for (int i = threadIdx.x; i < num_channels * size_per_group; i += blockDim.x) {
            const int element_idx = group_start + i;
            if (element_idx < input->numel()) {
                output[element_idx] = (input[element_idx] - mean) * inv_std;
            }
        }
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, int num_channels, int size_per_group) {
    const int total_elements = input.numel();
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    torch::Tensor output = torch::empty_like(input);
    group_norm_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_groups,
        num_channels,
        size_per_group
    );
    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, int num_channels, int size_per_group);
"""

# Load the optimized CUDA extension
group_norm_ext = load_inline(
    name='group_norm_ext',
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
        num_groups = self.gn.num_groups
        num_channels = self.gn.num_channels
        size_per_group = x.size(1) // num_groups
        return group_norm_ext.group_norm_cuda(x, num_groups, num_channels, size_per_group)