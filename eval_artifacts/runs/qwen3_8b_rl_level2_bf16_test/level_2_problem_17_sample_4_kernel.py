import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused Conv + InstanceNorm + Divide
source = """
#include <torch/extension.h>

__global__ void conv_instance_norm_div_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var, float eps,
    float divide_by, float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H * W) return;

    int c = idx % C;
    int spatial_idx = idx / C;
    int h = spatial_idx / W;
    int w = spatial_idx % W;

    float sum = 0.0f;
    for (int i = -padding; i <= kernel_size - padding; ++i) {
        for (int j = -padding; j <= kernel_size - padding; ++j) {
            int h_in = h + i;
            int w_in = w + j;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                int input_idx = N * C * H * W + c * H * W + h_in * W + w_in;
                sum += input[input_idx] * weight[i + padding][j + padding];
            }
        }
    }

    float mean = running_mean[c];
    float var = running_var[c];
    float inv_std = rsqrtf(var + eps);

    output[idx] = (sum + bias[c]) * inv_std / divide_by;
}

torch::Tensor conv_instance_norm_div_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float eps, float divide_by
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_size = weight.size(0);
    int stride = kernel_size;
    int padding = kernel_size / 2;

    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_instance_norm_div_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        divide_by,
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_instance_norm_div_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                          torch::Tensor running_mean, torch::Tensor running_var, float eps, float divide_by);
"""

# Load the CUDA extension
conv_instance_norm_div = load_inline(
    name='conv_instance_norm_div',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_instance_norm_div_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.instance_norm = nn.InstanceNorm2d(out_channels)
        self.divide_by = divide_by

    def forward(self, x):
        return conv_instance_norm_div.conv_instance_norm_div_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.instance_norm.running_mean,
            self.instance_norm.running_var,
            self.instance_norm.eps,
            self.divide_by
        )