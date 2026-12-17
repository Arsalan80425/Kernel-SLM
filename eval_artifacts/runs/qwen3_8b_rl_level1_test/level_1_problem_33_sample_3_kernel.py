import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused BatchNorm2d
source = """
#include <torch/extension.h>

__global__ void fused_bn_kernel(const float* input, float* output, const float* gamma, const float* beta,
                                const float* running_mean, const float* running_var, float eps,
                                int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float x = input[idx];
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    float normalized = (x - mean) * inv_std;
    float y = normalized * gamma[c] + beta[c];

    output[idx] = y;
}

torch::Tensor fused_bn_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                            torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_bn_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                            torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
fused_bn = load_inline(
    name='fused_bn',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_bn.fused_bn_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )