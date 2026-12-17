import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused InstanceNorm2d
source = """
#include <torch/extension.h>

__global__ void instance_norm_kernel(const float* input, float* output, int num_features, int H, int W, float eps) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_instances = num_features * H * W;
    for (int i = index; i < total_instances; i += gridDim.x * blockDim.x) {
        int n = i / (num_features * H * W);
        int c = (i / (H * W)) % num_features;
        int h = (i / W) % H;
        int w = i % W;

        int input_idx = n * num_features * H * W + c * H * W + h * W + w;
        float val = input[input_idx];

        float sum = val;
        float sum_sq = val * val;

        // Warp reduction for sum and sum_sq
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
            sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
        }

        float mean = sum / 16.0f;
        float var = (sum_sq - sum*mean) / 16.0f;

        // Second warp reduction for sum and sum_sq
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
            sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
        }

        float mean_final = sum / 16.0f;
        float var_final = (sum_sq - sum*mean_final) / 16.0f;

        float inv_std = rsqrtf(var_final + eps);
        float normalized = (val - mean_final) * inv_std;

        int output_idx = n * num_features * H * W + c * H * W + h * W + w;
        output[output_idx] = normalized;
    }
}

torch::Tensor instance_norm_cuda(torch::Tensor input, float eps) {
    int num_features = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_instances = num_features * H * W;
    int block_size = 256;
    int grid_size = (total_instances + block_size - 1) / block_size;

    auto output = torch::empty_like(input);
    instance_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_features,
        H,
        W,
        eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, float eps);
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
        return instance_norm_cuda.instance_norm_cuda(x, self.inorm.eps)