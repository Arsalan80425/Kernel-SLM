import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused BatchNorm2d
source = """
#include <torch/extension.h>

__global__ void batchnorm_kernel(const float* input, float* output, const float* weight, const float* bias, float* running_mean, float* running_var, float eps, int N, int C, int H, int W, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int c = (idx / (H * W)) % C;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    float x = input[idx];
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    float normalized = (x - mean) * inv_std;
    output[idx] = normalized * weight[c] + bias[c];
}

torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    batchnorm_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        N, C, H, W,
        total_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);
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