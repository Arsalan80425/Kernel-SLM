import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused clamp, softmax, and scale
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

__global__ void clamp_kernel(const float* input, float* output, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(fminf(input[idx], max_val), min_val);
    }
}

__global__ void spatial_softmax_kernel(const float* input, float* output, int B, int C, int spatial_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;

    int b = idx / C;
    int c = idx % C;

    float max_val = -INFINITY;
    for (int i = 0; i < spatial_size; ++i) {
        int input_idx = ((b * C + c) * spatial_size) + i;
        max_val = fmaxf(max_val, input[input_idx]);
    }

    float sum = 0.0f;
    for (int i = 0; i < spatial_size; ++i) {
        int input_idx = ((b * C + c) * spatial_size) + i;
        sum += expf(input[input_idx] - max_val);
    }

    float inv_sum = 1.0f / sum;
    for (int i = 0; i < spatial_size; ++i) {
        int input_idx = ((b * C + c) * spatial_size) + i;
        output[((b * C + c) * spatial_size) + i] = expf(input[input_idx] - max_val) * inv_sum;
    }
}

__global__ void fused_clamp_softmax_scale_kernel(const float* input, const float* scale, float* output, int B, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C) return;

    int b = idx / C;
    int c = idx % C;

    int spatial_size = D * H * W;
    int input_offset = ((b * C + c) * spatial_size);
    int output_offset = ((b * C + c) * spatial_size);

    // Clamp
    for (int i = 0; i < spatial_size; ++i) {
        input[input_offset + i] = fmaxf(fminf(input[input_offset + i], 1.0f), 0.0f);
    }

    // Compute max
    float max_val = -INFINITY;
    for (int i = 0; i < spatial_size; ++i) {
        max_val = fmaxf(max_val, input[input_offset + i]);
    }

    // Compute sum
    float sum = 0.0f;
    for (int i = 0; i < spatial_size; ++i) {
        sum += expf(input[input_offset + i] - max_val);
    }

    // Compute softmax and scale
    float inv_sum = 1.0f / sum;
    for (int i = 0; i < spatial_size; ++i) {
        output[output_offset + i] = expf(input[input_offset + i] - max_val) * inv_sum * scale[c];
    }
}

torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    int block_size = 256;
    int grid_size = (size + block_size - 1) / block_size;
    clamp_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, min_val, max_val);
    return output;
}

torch::Tensor spatial_softmax_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int spatial_size = input.size(2) * input.size(3) * input.size(4);
    int num_elements = B * C;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    spatial_softmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), B, C, spatial_size);
    return output;
}

torch::Tensor fused_clamp_softmax_scale_cuda(torch::Tensor input, torch::Tensor scale) {
    auto output = torch::empty_like(input);
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    int num_elements = B * C;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_clamp_softmax_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        B, C, D, H, W
    );
    return output;
}
"""

cpp_src = """
torch::Tensor clamp_cuda(torch::Tensor input, float min_val, float max_val);
torch::Tensor spatial_softmax_cuda(torch::Tensor input);
torch::Tensor fused_clamp_softmax_scale_cuda(torch::Tensor input, torch::Tensor scale);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['clamp_cuda', 'spatial_softmax_cuda', 'fused_clamp_softmax_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

    def forward(self, x):
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        x = custom_ops.clamp_cuda(x, self.clamp_min, self.clamp_max)
        x = custom_ops.fused_clamp_softmax_scale_cuda(x, self.scale)
        return x