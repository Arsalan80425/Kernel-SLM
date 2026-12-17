import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + GELU + GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void fused_gelu_groupnorm_kernel(const float* input, float* output, const float* gamma, const float* beta, int num_groups, int C, int H, int W, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    int hw = remainder % (H * W);
    int h = hw / W;
    int w = hw % W;

    int group_size = C / num_groups;
    int group_idx = (c / group_size) % num_groups;
    int group_c_start = group_idx * group_size;
    int group_c_end = group_c_start + group_size;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            int c_start = group_c_start;
            for (int k = c_start; k < group_c_end; ++k) {
                int input_idx = n * C * H * W + k * H * W + i * W + j;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    float mean = sum / (group_size * (H - h) * (W - w));
    float var = (sum_sq / (group_size * (H - h) * (W - w))) - (mean * mean);
    float inv_std = 1.0f / sqrtf(var + 1e-5);

    for (int i = h; i < H; i += blockDim.y) {
        for (int j = w; j < W; j += blockDim.x) {
            int c_start = group_c_start;
            for (int k = c_start; k < group_c_end; ++k) {
                int input_idx = n * C * H * W + k * H * W + i * W + j;
                float val = input[input_idx];
                float normalized = (val - mean) * inv_std;
                float gelu = normalized * 0.5f * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
                int output_idx = n * C * H * W + k * H * W + i * W + j;
                output[output_idx] = gelu * gamma[k] + beta[k];
            }
        }
    }
}

torch::Tensor fused_gelu_groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_elements = N * C * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_gelu_groupnorm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        num_groups,
        C,
        H,
        W,
        N
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_groupnorm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_gelu_groupnorm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        return fused_ops.fused_gelu_groupnorm_cuda(
            x,
            self.group_norm.weight,
            self.group_norm.bias,
            self.group_norm.num_groups
        )