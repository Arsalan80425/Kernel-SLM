import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused InstanceNorm2d
source = """
#include <torch/extension.h>

__global__ void instance_norm2d_kernel(const float* input, float* output, int num_features, float eps, int total_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    const int c = idx % num_features;
    const float val = input[idx];
    __shared__ float s_mean, s_var;

    __shared__ float sum[256];
    __shared__ float sum_sq[256];
    int lane = threadIdx.x % 256;
    int tile = threadIdx.x / 256;

    sum[lane] = 0.0f;
    sum_sq[lane] = 0.0f;

    for (int i = idx; i < total_elements; i += blockDim.x) {
        const int c_i = i % num_features;
        if (c_i == c) {
            const float val_i = input[i];
            sum[lane] += val_i;
            sum_sq[lane] += val_i * val_i;
        }
    }

    __syncthreads();

    float sum_tile = sum[lane];
    float sum_sq_tile = sum_sq[lane];

    if (tile == 0) {
        sum[0] = sum_tile;
        sum_sq[0] = sum_sq_tile;
    }

    __syncthreads();

    float mean = sum[0] / num_features;
    float var = sum_sq[0] / num_features - mean * mean;

    if (lane == 0) {
        s_mean = mean;
        s_var = var + eps;
    }

    __syncthreads();

    output[idx] = (input[idx] - s_mean) / sqrtf(s_var);
}

torch::Tensor instance_norm2d_cuda(torch::Tensor input, float eps) {
    auto output = torch::empty_like(input);
    const int total_elements = input.numel();
    const int num_features = input.size(1);

    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    instance_norm2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_features,
        eps,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm2d_cuda(torch::Tensor input, float eps);
"""

# Load the CUDA extension
instance_norm_cuda = load_inline(
    name='instance_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['instance_norm2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.inorm = nn.InstanceNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return instance_norm_cuda.instance_norm2d_cuda(x, self.inorm.eps)