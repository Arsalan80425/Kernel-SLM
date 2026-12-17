import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused BatchNorm2d
source = """
#include <torch/extension.h>

__global__ void batchnorm2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    int N,
    int C,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float x = input[idx];
    float inv_std = rsqrtf(running_var[c] + eps);

    float normalized = (x - running_mean[c]) * inv_std;
    float y = normalized * weight[c] + bias[c];

    output[idx] = y;
}

torch::Tensor batchnorm2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_elements = N * C * H * W;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    batchnorm2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
batchnorm_cuda = load_inline(
    name='batchnorm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['batchnorm2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return batchnorm_cuda.batchnorm2d_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )