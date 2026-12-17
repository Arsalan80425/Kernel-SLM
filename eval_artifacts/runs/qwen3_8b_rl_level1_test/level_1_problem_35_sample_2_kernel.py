import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for GroupNorm
source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, int N, int C, int H, int W, int group_size, float eps) {
    int group_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Calculate the starting index in the input tensor
    int start_n = group_idx / (C / group_size);
    int remaining_channels = group_idx % (C / group_size);
    int start_c = remaining_channels * group_size;

    // Calculate the total number of elements in the group
    int total_elements = group_size * H * W;

    // Compute sum and sum of squares
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = tid; i < total_elements; i += blockDim.x) {
        int n = start_n;
        int c = start_c + (i / (H * W));
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;
        int idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    // Block reduction for sum and sum_sq
    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];

    s_sum[tid] = sum;
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sum_sq[tid] += s_sum_sq[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mean = s_sum[0] / total_elements;
        float variance = (s_sum_sq[0] / total_elements) - (mean * mean);
        output[group_idx * N * H * W] = mean;
        output[group_idx * N * H * W + 1] = variance;
    }
    __syncthreads();

    // Normalize elements in the group
    for (int i = tid; i < total_elements; i += blockDim.x) {
        int n = start_n;
        int c = start_c + (i / (H * W));
        int hw = i % (H * W);
        int h = hw / W;
        int w = hw % W;
        int idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[idx];
        float inv_std = rsqrtf(s_sum_sq[0] / total_elements - (s_sum[0] / total_elements) * (s_sum[0] / total_elements) + eps);
        output[idx] = (val - (s_sum[0] / total_elements)) * inv_std;
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = C / num_groups;

    auto output = torch::empty_like(input);
    int num_blocks = num_groups;
    int block_size = 256;

    group_norm_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        group_size,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, float eps);
"""

# Load the CUDA extension
group_norm_extension = load_inline(
    name='group_norm_extension',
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
        return group_norm_extension.group_norm_cuda(x, self.gn.num_groups, self.gn.eps)