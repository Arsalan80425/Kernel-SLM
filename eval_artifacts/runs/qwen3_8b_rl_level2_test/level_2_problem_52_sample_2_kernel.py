import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernels for fused activation and BatchNorm
source = """
#include <torch/extension.h>

__global__ void activation_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float sp = log(1.0f + expf(x));
        float t = tanhf(sp);
        output[idx] = x * t;
    }
}

__global__ void batchnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                const float* running_mean, const float* running_var, float eps, 
                                int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int c = (idx / (H * W)) % C;
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = 1.0f / sqrtf(var + eps);

    float normalized = (input[idx] - mean) * inv_std;
    output[idx] = normalized * gamma[c] + beta[c];
}

torch::Tensor activation_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    activation_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                             torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int num_elements = N * C * H * W;

    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    batchnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        eps, N, C, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor activation_cuda(torch::Tensor input);
torch::Tensor batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                             torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['activation_cuda', 'batchnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        x = self.conv(x)
        x = custom_ops.activation_cuda(x)
        x = custom_ops.batchnorm_cuda(x, self.bn.weight, self.bn.bias, 
                                      self.bn.running_mean, self.bn.running_var, self.bn.eps)
        return x