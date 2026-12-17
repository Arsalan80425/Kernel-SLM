import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused group normalization
source = """
#include <torch/extension.h>

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                 int N, int C, int H, int W, int G, float eps) {
    const int group_idx = blockIdx.x;
    const int group_size = C / G;

    // Calculate total elements in group
    const int total_elements = group_size * H * W;

    // Each thread processes multiple elements
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < total_elements; i += stride) {
        const int n = (group_idx * group_size + i / (H * W)) / group_size;
        const int c = group_idx * group_size + i / (H * W) % group_size;
        const int hw = i % (H * W);
        const int h = hw / W;
        const int w = hw % W;

        const int input_idx = n * C * H * W + c * H * W + h * W + w;
        const float val = input[input_idx];

        sum += val;
        sum_sq += val * val;
    }

    // Block reduction for sum and sum_sq
    __shared__ float shared_sum[256];
    __shared__ float shared_sum_sq[256];
    shared_sum[tid] = sum;
    shared_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
            shared_sum_sq[tid] += shared_sum_sq[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float mean = shared_sum[0] / total_elements;
        const float var = (shared_sum_sq[0] / total_elements) - (mean * mean);
        const float inv_std = rsqrtf(var + eps);
        
        // Apply affine transformation
        const float gamma_val = gamma[group_idx];
        const float beta_val = beta[group_idx];
        
        for (int i = 0; i < total_elements; i += blockDim.x) {
            const int n = (group_idx * group_size + i / (H * W)) / group_size;
            const int c = group_idx * group_size + i / (H * W) % group_size;
            const int hw = i % (H * W);
            const int h = hw / W;
            const int w = hw % W;

            const int input_idx = n * C * H * W + c * H * W + h * W + w;
            const float val = input[input_idx];
            output[input_idx] = (val - mean) * inv_std * gamma_val + beta_val;
        }
    }
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int G = num_groups;

    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = G;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        N, C, H, W, G, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups, torch::Tensor gamma, torch::Tensor beta, float eps);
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
        return group_norm_extension.group_norm_cuda(
            x,
            self.gn.num_groups,
            self.gn.weight,
            self.gn.bias,
            self.gn.eps
        )