import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused batchnorm2d
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask /= 2) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_batchnorm2d_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    int N,
    int C,
    int H,
    int W,
    bool affine,
    bool training
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int b = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < blockDim.x; ++i) {
        int current_idx = idx + i * (C * H * W);
        if (current_idx < total_elements) {
            int current_b = current_idx / (C * H * W);
            int current_c = (current_idx / (H * W)) % C;
            int current_h = (current_idx / W) % H;
            int current_w = current_idx % W;
            if (b == current_b && c == current_c && h == current_h && w == current_w) {
                float val = input[current_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    float mean, inv_std;
    if (training) {
        float sum_sq_normalized = sum_sq - (sum * sum) / (N * H * W);
        float variance = sum_sq_normalized / (N * H * W);
        mean = sum / (N * H * W);
        inv_std = rsqrtf(variance + eps);
        running_mean[c] = mean;
        running_var[c] = variance;
    } else {
        mean = running_mean[c];
        inv_std = rsqrtf(running_var[c] + eps);
    }

    for (int i = 0; i < blockDim.x; ++i) {
        int current_idx = idx + i * (C * H * W);
        if (current_idx < total_elements) {
            int current_b = current_idx / (C * H * W);
            int current_c = (current_idx / (H * W)) % C;
            int current_h = (current_idx / W) % H;
            int current_w = current_idx % W;
            if (b == current_b && c == current_c && h == current_h && w == current_w) {
                float val = input[current_idx];
                float normalized = (val - mean) * inv_std;
                output[current_idx] = affine ? (gamma[c] * normalized + beta[c]) : normalized;
            }
        }
    }
}

torch::Tensor fused_batchnorm2d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    bool affine,
    bool training
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    fused_batchnorm2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        affine ? gamma.data_ptr<float>() : nullptr,
        affine ? beta.data_ptr<float>() : nullptr,
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        N, C, H, W,
        affine,
        training
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_batchnorm2d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    bool affine,
    bool training
);
"""

# Load the CUDA extension
fused_batchnorm = load_inline(
    name='fused_batchnorm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_batchnorm2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_batchnorm.fused_batchnorm2d_cuda(
            x,
            self.bn.weight if self.bn.affine else torch.empty(0),
            self.bn.bias if self.bn.affine else torch.empty(0),
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps,
            self.bn.affine,
            self.bn.training
        )