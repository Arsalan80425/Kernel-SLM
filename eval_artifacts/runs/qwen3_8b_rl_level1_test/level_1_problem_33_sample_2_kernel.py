import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused batch normalization
source = """
#include <torch/extension.h>

__global__ void fused_batchnorm2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    float eps,
    int B,
    int C,
    int H,
    int W
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * H * W;
    if (index >= total_elements) return;

    int c = (index / (H * W)) % C;
    float mean = running_mean[c];
    float var = running_var[c];

    float inv_std = rsqrtf(var + eps);
    float normalized = (input[index] - mean) * inv_std;
    output[index] = normalized * weight[c] + bias[c];
}

torch::Tensor fused_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int num_blocks = (B * C * H * W + 256) / 256;
    fused_batchnorm2d_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        B, C, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_batchnorm_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
"""

# Compile and load the CUDA extension
fused_batchnorm = load_inline(
    name='fused_batchnorm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_batchnorm_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features=num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_batchnorm.fused_batchnorm_cuda(
            x,
            self.bn.weight,
            self.bn.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.eps
        )