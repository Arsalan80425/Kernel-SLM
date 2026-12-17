import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for InstanceNorm2d
source = """
#include <torch/extension.h>

__global__ void instance_norm_kernel(const float* input, float* output, int N, int C, int H, int W, const float* gamma, const float* beta, float eps) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int tid = threadIdx.x;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < H * W; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int index = n * C * H * W + c * H * W + h * W + w;
        float val = input[index];

        sum += val;
        sum_sq += val * val;
    }

    // Block reduction for sum and sum_sq
    __shared__ float s_sum[256], s_sum_sq[256];
    s_sum[tid] = sum;
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sum_sq[tid] += s_sum_sq[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mean = s_sum[0] / (H * W);
        float var = (s_sum_sq[0] / (H * W)) - (mean * mean);
        float inv_std = rsqrtf(var + eps);
        s_sum[0] = mean;
        s_sum_sq[0] = inv_std;
    }
    __syncthreads();

    float mean = s_sum[0];
    float inv_std = s_sum_sq[0];

    for (int i = tid; i < H * W; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int index = n * C * H * W + c * H * W + h * W + w;
        float val = input[index];
        float normalized = (val - mean) * inv_std;

        if (gamma) normalized *= gamma[c];
        if (beta) normalized += beta[c];

        output[index] = normalized;
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    torch::Tensor output = torch::empty_like(input);
    dim3 grid(N, C);
    dim3 block(256);

    instance_norm_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        gamma.defined() ? gamma.const_data_ptr<float>() : nullptr,
        beta.defined() ? beta.const_data_ptr<float>() : nullptr,
        eps
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
"""

# Load the CUDA extension
instance_norm_ext = load_inline(
    name='instance_norm_ext',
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
        return instance_norm_ext.instance_norm_cuda(x, gamma, beta, self.inorm.eps)