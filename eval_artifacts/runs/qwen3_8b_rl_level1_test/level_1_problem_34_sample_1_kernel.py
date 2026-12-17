import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused InstanceNorm2d
source = """
#include <torch/extension.h>

__global__ void instance_norm2d_kernel(
    const float* input, float* output,
    const float* gamma, const float* beta,
    float eps,
    int N, int C, int H, int W,
    int num_elements
) {
    int nc_idx = blockIdx.x;
    int n = nc_idx / C;
    int c = nc_idx % C;

    if (n >= N || c >= C) return;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    // Compute sum and sum_sq using warp reductions
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[idx];
        sum += val;
        sum_sq += val * val;
    }

    __shared__ float s_sum[256];
    __shared__ float s_sum_sq[256];

    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    // Warp-level reduction for sum
    s_sum[warp_id] = (lane_id < (blockDim.x + 31) / 32) ? sum : 0.0f;
    __syncthreads();

    sum = (lane_id < 32) ? s_sum[lane_id] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane_id == 0) {
        s_sum[warp_id] = sum;
    }
    __syncthreads();

    // Warp-level reduction for sum_sq
    s_sum_sq[warp_id] = (lane_id < (blockDim.x + 31) / 32) ? sum_sq : 0.0f;
    __syncthreads();

    sum_sq = (lane_id < 32) ? s_sum_sq[lane_id] : 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    if (lane_id == 0) {
        s_sum_sq[warp_id] = sum_sq;
    }
    __syncthreads();

    // Final reduction for sum and sum_sq
    float total_sum = 0.0f;
    float total_sum_sq = 0.0f;
    for (int offset = 16; offset > 0; offset /= 2) {
        total_sum += __shfl_down_sync(0xffffffff, s_sum[warp_id], offset);
        total_sum_sq += __shfl_down_sync(0xffffffff, s_sum_sq[warp_id], offset);
    }

    if (threadIdx.x == 0) {
        s_sum[warp_id] = total_sum;
        s_sum_sq[warp_id] = total_sum_sq;
    }
    __syncthreads();

    float mean = s_sum[0] / num_elements;
    float var = (s_sum_sq[0] / num_elements) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    // Apply normalization and affine transformation
    for (int i = threadIdx.x; i < H * W; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = n * C * H * W + c * H * W + h * W + w;
        float val = (input[idx] - mean) * inv_std;
        if (gamma && beta) {
            val = val * gamma[c] + beta[c];
        }
        output[idx] = val;
    }
}

torch::Tensor instance_norm_cuda(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
    float eps, bool affine
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int num_elements = H * W;

    auto output = torch::empty_like(input);
    int total_blocks = N * C;

    dim3 grid(total_blocks);
    dim3 block(256);

    instance_norm2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        affine ? gamma.data_ptr<float>() : nullptr,
        affine ? beta.data_ptr<float>() : nullptr,
        eps,
        N, C, H, W, num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, bool affine);
"""

# Load the CUDA extension
instance_norm_cuda = load_inline(
    name='instance_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['instance_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gamma = self.inorm.weight if self.inorm.affine else torch.empty(0)
        beta = self.inorm.bias if self.inorm.affine else torch.empty(0)
        return instance_norm_cuda.instance_norm_cuda(x, gamma, beta, self.inorm.eps, self.inorm.affine)