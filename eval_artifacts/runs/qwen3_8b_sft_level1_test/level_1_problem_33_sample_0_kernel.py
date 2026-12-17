import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused BatchNorm forward
source = """
#include <torch/extension.h>

__global__ void batchnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                 const float* running_mean, const float* running_var, float eps, 
                                 int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    float x = input[idx];
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);
    float normalized = (x - mean) * inv_std;
    output[idx] = normalized * gamma[c] + beta[c];
}

torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                             torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int64_t num_elements = input.numel();
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    const int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;
    batchnorm_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        N, C, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                             torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
batchnorm_extension = load_inline(
    name='batchnorm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['batchnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return batchnorm_extension.batchnorm_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )