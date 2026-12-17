import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + GroupNorm + Mean
source = """
#include <torch/extension.h>

__global__ void group_norm_mean_kernel(const float* input, float* output, int B, int G, int C, int D, int H, int W, float eps) {
    int group_idx = blockIdx.x;
    if (group_idx >= G) return;

    int num_elements = B * D * H * W;
    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = threadIdx.x; i < num_elements; i += blockDim.x) {
        int idx = group_idx * num_elements + i;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];

    s_sum[threadIdx.x] = sum;
    s_sum_sq[threadIdx.x] = sum_sq;
    __syncthreads();

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
            s_sum_sq[threadIdx.x] += s_sum_sq[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mean = s_sum[0] / num_elements;
        float var = s_sum_sq[0]/num_elements - mean*mean;
        float inv_std = rsqrtf(var + eps);
        output[group_idx] = inv_std;
    }
}

torch::Tensor group_norm_mean_cuda(torch::Tensor input, int num_groups, float eps) {
    auto sizes = input.sizes();
    int B = sizes[0];
    int C = sizes[1];
    int D = sizes[2];
    int H = sizes[3];
    int W = sizes[4];
    int G = num_groups;

    auto output = torch::empty({G}, input.options());

    int num_elements = B * D * H * W;
    int block_size = 256;
    int grid_size = G;

    group_norm_mean_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, G, C, D, H, W, eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor group_norm_mean_cuda(torch::Tensor input, int num_groups, float eps);
"""

# Load CUDA extension
group_norm_mean = load_inline(
    name='group_norm_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['group_norm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        return group_norm_mean.group_norm_mean_cuda(
            self.conv(x), 
            self.group_norm.num_groups, 
            self.group_norm.eps
        )