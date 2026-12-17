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
    int num_elements,
    int total_elements,
    float eps
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Calculate channel index
    const int channel = idx % total_elements;

    // Get batch norm parameters
    const float mean = running_mean[channel];
    const float var = running_var[channel];
    const float inv_std = rsqrtf(var + eps);

    // Compute normalized value
    const float x = input[idx];
    const float normalized = (x - mean) * inv_std;

    // Apply affine transformation
    output[idx] = normalized * gamma[channel] + beta[channel];
}

torch::Tensor batchnorm2d_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps
) {
    const int num_elements = input.numel();
    const int total_elements = input.size(1) * input.size(2) * input.size(3);
    
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    
    batchnorm2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        num_elements,
        total_elements,
        eps
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor batchnorm2d_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                              torch::Tensor running_mean, torch::Tensor running_var, float eps);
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