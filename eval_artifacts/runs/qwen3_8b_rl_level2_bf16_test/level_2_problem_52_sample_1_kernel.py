import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused activation and batchnorm
source = """
#include <torch/extension.h>

__global__ void fused_activation_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float x = input[idx];
    float sp = log1pf(expf(x));
    float t = tanhf(sp);
    output[idx] = x * t;
}

__global__ void fused_batchnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                      const float* running_mean, const float* running_var, float eps, 
                                      int N, int C, int H, int W, bool training) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    float x = input[idx];
    float mean = training ? 0.0f : running_mean[c];
    float var = training ? 0.0f : running_var[c];

    float inv_std = rsqrtf(var + eps);
    float normalized = (x - mean) * inv_std;
    float y = normalized * gamma[c] + beta[c];
    output[idx] = y;
}

torch::Tensor fused_activation_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_activation_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), 
                                                       input.size(0), input.size(1), input.size(2), input.size(3));
    return output;
}

torch::Tensor fused_batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                                   torch::Tensor running_mean, torch::Tensor running_var, float eps, bool training) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_batchnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(), eps,
        input.size(0), input.size(1), input.size(2), input.size(3), training
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input);
torch::Tensor fused_batchnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, 
                                   torch::Tensor running_mean, torch::Tensor running_var, float eps, bool training);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda', 'fused_batchnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum)

    def forward(self, x):
        x = self.conv(x)
        x = custom_ops.fused_activation_cuda(x)
        x = custom_ops.fused_batchnorm_cuda(x, self.bn.weight, self.bn.bias, 
                                            self.bn.running_mean, self.bn.running_var, 
                                            self.bn.eps, self.training)
        return x