import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for RMSNorm
source = """
#include <torch/extension.h>

__global__ void rmsnorm_kernel(const float* input, float* output, const float* weight, float eps, int num_features, int spatial_size) {
    const int batch_idx = blockIdx.x;
    const int tid = threadIdx.x;

    // Compute sum of squares for feature dimension
    float sum_sq = 0.0f;
    for (int f = tid; f < num_features; f += blockDim.x) {
        const float val = input[batch_idx * num_features * spatial_size + f * spatial_size];
        sum_sq += val * val;
    }

    // Block reduction for sum
    __shared__ float shared[32];
    shared[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float mean = shared[0] / num_features;
        float inv_rms = rsqrtf(mean + eps);
        if (weight != nullptr) inv_rms *= weight[0];
        output[batch_idx * num_features * spatial_size] = inv_rms;
    }
    __syncthreads();

    // Apply normalization
    for (int f = tid; f < num_features; f += blockDim.x) {
        const float val = input[batch_idx * num_features * spatial_size + f * spatial_size];
        output[batch_idx * num_features * spatial_size + f * spatial_size] = val * output[batch_idx * num_features * spatial_size];
    }
}

torch::Tensor rmsnorm_cuda(torch::Tensor input, torch::Tensor weight, float eps) {
    int batch_size = input.size(0);
    int num_features = input.size(1);
    int spatial_size = input.numel() / (batch_size * num_features);
    
    auto output = torch::empty_like(input);
    const float* w_ptr = (weight.defined()) ? weight.data_ptr<float>() : nullptr;
    rmsnorm_kernel<<<batch_size, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        w_ptr,
        eps,
        num_features,
        spatial_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor rmsnorm_cuda(torch::Tensor input, torch::Tensor weight, float eps);
"""

# Load CUDA extension
rmsnorm = load_inline(
    name='rmsnorm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['rmsnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rmsnorm.rmsnorm_cuda(x, self.weight, self.eps)

# Maintain original submodule names and state dict keys
def get_init_inputs():
    return [ModelNew.__init__.__annotations__["self"].__name__]  # Return any valid input for initialization