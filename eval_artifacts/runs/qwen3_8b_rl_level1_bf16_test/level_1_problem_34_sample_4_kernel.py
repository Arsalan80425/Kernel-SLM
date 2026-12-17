import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused InstanceNorm2d
source = """
#include <torch/extension.h>

__global__ void instance_norm_kernel(const float* input, float* output, 
                                    const float* gamma, const float* beta, 
                                    int num_features, int H, int W, 
                                    float eps, int total_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    const int n = idx / (num_features * H * W);
    const int c = (idx / (H * W)) % num_features;
    const int h = (idx / W) % H;
    const int w = idx % W;

    const float* gamma_val = gamma ? &gamma[c] : nullptr;
    const float* beta_val = beta ? &beta[c] : nullptr;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = 0; i < H; ++i) {
        for (int j = 0; j < W; ++j) {
            const int input_idx = n * num_features * H * W + c * H * W + i * W + j;
            const float val = input[input_idx];
            sum += val;
            sum_sq += val * val;
        }
    }

    const float mean = sum / (H * W);
    const float var = (sum_sq / (H * W)) - (mean * mean);
    const float inv_std = rsqrtf(var + eps);

    const float* scale = gamma_val ? gamma_val : &__float_one;
    const float* shift = beta_val ? beta_val : &__float_zero;

    const float out_val = (input[idx] - mean) * inv_std * *scale + *shift;
    output[idx] = out_val;
}

torch::Tensor instance_norm_cuda(torch::Tensor input, 
                                 torch::Tensor gamma, 
                                 torch::Tensor beta,
                                 float eps) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int total_elements = N * C * H * W;

    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    instance_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        C,
        H,
        W,
        eps,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor instance_norm_cuda(torch::Tensor input, 
                                 torch::Tensor gamma, 
                                 torch::Tensor beta,
                                 float eps);
"""

# Load the CUDA extension
instance_norm_ext = load_inline(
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
        return instance_norm_ext.instance_norm_cuda(x, gamma, beta, self.inorm.eps)