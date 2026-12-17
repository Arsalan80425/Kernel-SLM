import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose + BatchNorm + Scale
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>

__global__ void fused_bn_scale_kernel(const float* input, float* output, const float* gamma, const float* beta, float eps, float scale, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        float inv_std = rsqrtf(val * val + eps);
        val = (val * inv_std * gamma[0] + beta[0]) * scale;
        output[idx] = val;
    }
}

torch::Tensor fused_bn_scale_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_bn_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        scale,
        num_elements
    );
    return output;
}

torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    auto output = torch::empty({N, C_out, H_in - kernel_h + 1, W_in - kernel_w + 1}, input.options());

    const float *input_ptr = input.data_ptr<float>();
    const float *weight_ptr = weight.data_ptr<float>();
    const float *bias_ptr = bias.data_ptr<float>();
    float *output_ptr = output.data_ptr<float>();

    const int block_size = 256;
    const int grid_size = N * C_out * (H_in - kernel_h + 1) * (W_in - kernel_w + 1);
    conv2d_kernel<<<grid_size / block_size + 1, block_size>>>(
        input_ptr, weight_ptr, bias_ptr, output_ptr,
        C_in, H_in, W_in, C_out,
        kernel_h, kernel_w,
        stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_bn_scale_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, float eps, float scale);
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int stride_h, int stride_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_bn_scale_cuda', 'conv2d_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bn = nn.BatchNorm2d(out_channels)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        stride_h = self.conv.stride[0]
        stride_w = self.conv.stride[1]
        x = fused_ops.conv2d_cuda(x, self.conv.weight, self.conv.bias, stride_h, stride_w)
        return fused_ops.fused_bn_scale_cuda(x, self.bn.weight, self.bn.bias, self.bn.eps, self.scaling_factor)