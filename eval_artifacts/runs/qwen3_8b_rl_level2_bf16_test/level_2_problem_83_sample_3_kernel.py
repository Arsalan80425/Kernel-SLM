import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv3d + GroupNorm + Min + Clamp + Dropout
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = min(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__global__ void group_norm_min_clamp_dropout_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int groups, float eps, float min_val, float max_val, float p, int seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * D * H * W);
    int c = (idx / (D * H * W)) % C;
    int d = (idx / (H * W)) % D;
    int h = (idx / W) % H;
    int w = idx % W;

    // Compute output channel index
    int g = c / groups;
    int c_in_group = c % groups;
    int C_out_group = C / groups;

    // Compute spatial window start indices
    int start_d = d - (kernel_d / 2);
    int start_h = h - (kernel_h / 2);
    int start_w = w - (kernel_w / 2);

    // Clamp window bounds
    start_d = max(0, start_d);
    start_h = max(0, start_h);
    start_w = max(0, start_w);
    int end_d = min(D, start_d + kernel_d);
    int end_h = min(H, start_h + kernel_h);
    int end_w = min(W, start_w + kernel_w);

    // Initialize reduction variables
    float sum = 0.0f, sum_sq = 0.0f;
    int count = 0;

    // Compute mean and variance
    for (int i = start_d; i < end_d; ++i) {
        for (int j = start_h; j < end_h; ++j) {
            for (int k = start_w; k < end_w; ++k) {
                int input_idx = n * C * D * H * W + c * D * H * W + i * H * W + j * W + k;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
                count++;
            }
        }
    }

    float mean = sum / count;
    float var = (sum_sq / count) - (mean * mean);
    float inv_std = rsqrtf(var + eps);

    // Apply GroupNorm and min/clamp
    float norm_val = (input[idx] - mean) * inv_std * weight[c] + bias[c];
    norm_val = fminf(norm_val, min_val);
    norm_val = fmaxf(norm_val, max_val);

    // Apply Dropout
    int offset = seed * 1024;
    int64_t r = (int64_t)threadIdx.x * 1024 + blockIdx.x * 1024 * blockDim.x + offset;
    r = (r * 283) % 1024;
    float drop_mask = (r < p * 1024) ? 1.0f : 0.0f;
    output[idx] = norm_val * drop_mask;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int groups, float eps, float min_val, float max_val, float p, int seed
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int total_elements = N * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    group_norm_min_clamp_dropout_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        groups, eps, min_val, max_val, p, seed
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int groups, float eps, float min_val, float max_val, float p, int seed
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout_p = dropout_p
        self.seed = 0

    def forward(self, x):
        # Extract parameters
        weight = self.norm.weight
        bias = self.norm.bias
        kernel_size = list(self.conv.kernel_size)
        stride = list(self.conv.stride)
        padding = list(self.conv.padding)
        groups = self.norm.num_groups

        # Compute output shape
        d_out = (x.size(2) + 2 * padding[0] - kernel_size[0]) // stride[0] + 1
        h_out = (x.size(3) + 2 * padding[1] - kernel_size[1]) // stride[1] + 1
        w_out = (x.size(4) + 2 * padding[2] - kernel_size[2]) // stride[2] + 1
        output_size = [x.size(0), self.conv.out_channels, d_out, h_out, w_out]

        # Launch fused kernel
        return fused_ops.fused_ops_cuda(
            x, weight, bias,
            kernel_size[0], kernel_size[1], kernel_size[2],
            stride[0], stride[1], stride[2],
            groups, self.norm.eps, self.norm.min_val, self.norm.max_val,
            self.dropout_p, self.seed
        )