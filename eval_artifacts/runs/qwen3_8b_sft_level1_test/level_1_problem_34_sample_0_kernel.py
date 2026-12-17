import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for instance normalization
source = """
#include <torch/extension.h>

__global__ void instance_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    int group_size = N * H * W;
    int group_idx = n * group_size + h * W + w;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        int input_idx = group_idx + i * group_size;
        float val = input[input_idx];
        sum += val;
        sum_sq += val * val;
    }

    __shared__ float s_sum, s_sum_sq;
    __syncthreads();

    if (threadIdx.x == 0) {
        s_sum = sum;
        s_sum_sq = sum_sq;
        __syncthreads();
        s_sum /= N;
        s_sum_sq /= N;
        float variance = s_sum_sq - s_sum * s_sum;
        float inv_std = rsqrtf(variance + eps);
        s_sum = s_sum * inv_std;
        s_sum_sq = beta[c] + gamma[c] * s_sum;
    }
    __syncthreads();

    int input_idx = group_idx + threadIdx.x * group_size;
    if (input_idx < N * C * H * W) {
        float val = input[input_idx];
        float normalized = (val - s_sum) * s_sum;
        output[input_idx] = normalized * s_sum_sq + beta[c] + gamma[c] * s_sum;
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    auto output = torch::empty_like(input);

    int num_elements = N * C * H * W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    instance_norm_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        eps,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps);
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
        self.inorm = nn.InstanceNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return instance_norm_cuda.instance_norm_cuda(
            x,
            self.inorm.weight,
            self.inorm.bias,
            self.inorm.eps
        )