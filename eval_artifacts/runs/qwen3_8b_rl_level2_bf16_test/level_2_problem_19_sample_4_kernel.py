import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused GELU + GroupNorm
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

__global__ void fused_gelu_groupnorm_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    int N, int C, int H, int W,
    int G, int C_per_G
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    int n = idx / (C * H * W);
    int remainder = idx % (C * H * W);
    int c = remainder / (H * W);
    int hw = remainder % (H * W);
    int h = hw / W;
    int w = hw % W;

    int g = c / C_per_G;
    int c_in_group = c % C_per_G;

    float val = input[idx];
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    __shared__ float sum_shared[128];
    __shared__ float sum_sq_shared[128];

    int tid = threadIdx.x;
    int group_start = (g * C_per_G) * H * W;
    int group_end = ((g + 1) * C_per_G) * H * W;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int i = tid; i < group_end; i += blockDim.x) {
        int c_in_group_i = (i / (H * W)) % C_per_G;
        if (c_in_group_i == c_in_group) {
            sum += input[i];
            sum_sq += input[i] * input[i];
        }
    }

    sum_shared[tid] = sum;
    sum_sq_shared[tid] = sum_sq;
    __syncthreads();

    float group_sum = 0.0f;
    float group_sum_sq = 0.0f;

    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            group_sum += sum_shared[tid + stride];
            group_sum_sq += sum_sq_shared[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sum_shared[0] = group_sum;
        sum_sq_shared[0] = group_sum_sq;
        __syncthreads();
    }

    float mean = sum_shared[0] / C_per_G;
    float var = sum_sq_shared[0] / C_per_G - mean * mean;
    float inv_std = rsqrtf(var + 1e-5f);

    float normalized = (gelu - mean) * inv_std;
    output[idx] = normalized * gamma[c] + beta[c];
}

torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int G = num_groups;
    int C_per_G = C / G;

    const int block_size = 256;
    int num_blocks = (N * C * H * W + block_size - 1) / block_size;

    fused_gelu_groupnorm_kernel<<<num_blocks, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.contiguous().data_ptr<float>(),
        beta.contiguous().data_ptr<float>(),
        N, C, H, W,
        G, C_per_G
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_gelu_groupnorm_cuda(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    int num_groups
);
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
        x = self.conv_transpose(x)
        return fused_ops.fused_gelu_groupnorm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups)