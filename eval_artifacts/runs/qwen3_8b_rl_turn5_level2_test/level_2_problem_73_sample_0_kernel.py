import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv + BN + Scale
source = """
#include <torch/extension.h>

__global__ void fused_conv_bn_scale_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N,
    int C,
    int H,
    int W,
    int kernel_size,
    float eps,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    // Calculate 4D indices
    int n = idx / (C * H * W);
    int c = (idx / (H * W)) % C;
    int h = (idx / W) % H;
    int w = idx % W;

    // Get batch norm parameters
    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    // Apply batch norm and scaling
    output[idx] = (input[idx] - mean) * inv_std * gamma[c] * scaling_factor + beta[c];
}

torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float scaling_factor
) {
    auto output = torch::empty_like(input);
    int64_t num_elements = input.numel();
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_bn_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3),
        kernel_size,
        eps,
        scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_bn_scale_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float scaling_factor
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_bn_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_bn_scale_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.weight,
            self.bn.bias,
            self.bn.eps,
            self.scaling_factor
        )