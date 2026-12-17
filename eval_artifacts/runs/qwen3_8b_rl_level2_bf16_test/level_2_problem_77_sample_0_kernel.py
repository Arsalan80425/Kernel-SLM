import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused scale, batch norm, and global average pooling
source = """
#include <torch/extension.h>

__global__ void fused_scale_bn_pool_kernel(
    const float* input,
    float* output,
    int num_elements,
    float scale,
    const float* gamma,
    const float* beta,
    float inv_std,
    float eps,
    int batch_size,
    int channels,
    int D,
    int H,
    int W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels) return;

    int batch = idx / channels;
    int channel = idx % channels;

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                int input_idx = batch * channels * D * H * W + channel * D * H * W + d * H * W + h * W + w;
                sum += input[input_idx];
            }
        }
    }

    float mean = sum / num_elements;
    float variance = (sum * sum) / num_elements - (mean * mean);
    float std = sqrtf(variance + eps);
    float inv_std_val = inv_std;

    float bn_val = (sum * inv_std_val) * gamma[channel] + beta[channel];

    output[batch * channels + channel] = (bn_val * scale) * inv_std_val;
}

torch::Tensor fused_scale_bn_pool_cuda(
    torch::Tensor input,
    float scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    float inv_std,
    float eps
) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int num_elements = D * H * W;

    auto output = torch::empty({batch_size, channels}, input.options());

    int total = batch_size * channels;
    const int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;

    fused_scale_bn_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        scale,
        gamma.const_data_ptr<float>(),
        beta.const_data_ptr<float>(),
        inv_std,
        eps,
        batch_size,
        channels,
        D,
        H,
        W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_scale_bn_pool_cuda(
    torch::Tensor input,
    float scale,
    torch::Tensor gamma,
    torch::Tensor beta,
    float inv_std,
    float eps
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_scale_bn_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_scale_bn_pool_cuda(
            x,
            self.scale_factor,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_var.rsqrt().clamp_min(1e-8).to(x.dtype),
            self.batch_norm.eps
        )
        return x