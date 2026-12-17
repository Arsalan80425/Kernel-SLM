import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused BatchNorm2d
source = """
#include <torch/extension.h>

__global__ void batchnorm2d_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    int N,
    int C,
    int H,
    int W
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    const int c = (idx / (H * W)) % C;
    const float mean = running_mean[c];
    const float var = running_var[c];
    const float inv_std = rsqrtf(var + eps);
    
    const float x = input[idx];
    const float normalized = (x - mean) * inv_std;
    output[idx] = normalized * gamma[c] + beta[c];
}

torch::Tensor batchnorm2d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    
    auto output = torch::empty_like(input);
    const int num_elements = N * C * H * W;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    batchnorm2d_kernel<<<grid_size, block_size>>>(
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
torch::Tensor batchnorm2d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
);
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
        self.bn = nn.BatchNorm2d(num_features)
        self.register_buffer('gamma', self.bn.weight)
        self.register_buffer('beta', self.bn.bias)
        self.register_buffer('running_mean', self.bn.running_mean)
        self.register_buffer('running_var', self.bn.running_var)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return batchnorm_cuda.batchnorm2d_cuda(
            x,
            self.gamma,
            self.beta,
            self.running_mean,
            self.running_var,
            self.bn.eps
        )