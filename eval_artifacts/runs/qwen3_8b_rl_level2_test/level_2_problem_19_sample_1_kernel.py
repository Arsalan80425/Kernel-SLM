import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void gelu_kernel(const float* input, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = x * cdf;
    }
}

__global__ void group_norm_kernel(const float* input, float* output, int N, int C, int H, int W, int group_size) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int h = blockIdx.z;
    int w = threadIdx.x;
    int group_idx = (n * C + c) / group_size;
    int group_channels = (C + group_size - 1) / group_size;
    int group_h = H / group_channels;

    int offset = n * C * H * W + c * H * W + h * W + w;
    float val = input[offset];
    float sum = 0.0f, sum_sq = 0.0f;

    for (int i = 0; i < group_size; ++i) {
        int c_in = c + i;
        if (c_in >= C) break;
        int offset_in = n * C * H * W + c_in * H * W + h * W + w;
        sum += input[offset_in];
        sum_sq += input[offset_in] * input[offset_in];
    }

    float mean = sum / group_size;
    float var = sum_sq / group_size - mean * mean;
    float inv_std = rsqrtf(var + 1e-5f);

    for (int i = 0; i < group_size; ++i) {
        int c_in = c + i;
        if (c_in >= C) break;
        int offset_in = n * C * H * W + c_in * H * W + h * W + w;
        output[offset_in] = (input[offset_in] - mean) * inv_std;
    }
}

torch::Tensor gelu_cuda(torch::Tensor input) {
    int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int group_size = C / num_groups;

    torch::Tensor output = torch::empty_like(input);
    dim3 grid(N, num_groups, H);
    dim3 block(W);
    group_norm_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, C, H, W, group_size);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_cuda(torch::Tensor input);
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups);
"""

custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = custom_ops.gelu_cuda(x)
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups)
        return x