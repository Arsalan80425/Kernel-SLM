import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void swish_hardswish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        float swish = x * (1.0f / (1.0f + expf(-3.0f * x)));
        float hardswish = fminf(fmaxf(swish + 3.0f, 0.0f), 6.0f) / 6.0f;
        output[idx] = hardswish;
    }
}

__global__ void group_norm_kernel(const float* input, float* output, const float* gamma, const float* beta, 
                                  int B, int G, int C, int D, int H, int W, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * G * D * H * W) return;

    int n = idx / (G * D * H * W);
    int g = (idx / (D * H * W)) % G;
    int c = (idx / (D * W)) % C;
    int d = (idx / W) % D;
    int h = idx % H;

    int c_in_group = C / G;
    int c_start = g * c_in_group;
    int c_end = c_start + c_in_group;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int i = c_start; i < c_end; ++i) {
        int offset = n * G * C * D * H * W + g * C * D * H * W + i * D * H * W + d * H * W + h * W;
        sum += input[offset];
        sum_sq += input[offset] * input[offset];
    }

    float mean = sum / c_in_group;
    float var = sum_sq / c_in_group - mean * mean;
    float inv_std = rsqrtf(var + eps);

    for (int i = c_start; i < c_end; ++i) {
        int offset = n * G * C * D * H * W + g * C * D * H * W + i * D * H * W + d * H * W + h * W;
        float normalized = (input[offset] - mean) * inv_std;
        output[offset] = normalized * gamma[i] + beta[i];
    }
}

torch::Tensor swish_hardswish_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    swish_hardswish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps) {
    TORCH_CHECK(input.dim() == 5, "Input must be 5D (N, G, C, D, H, W)");
    int B = input.size(0);
    int G = input.size(1);
    int C = input.size(2);
    int D = input.size(3);
    int H = input.size(4);
    int W = input.size(5);

    auto output = torch::empty_like(input);
    const int block_size = 256;
    int num_blocks = (B * G * D * H * W + block_size - 1) / block_size;

    group_norm_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), 
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        B, G, C, D, H, W, eps
    );
    return output;
}
"""

cpp_src = """
torch::Tensor swish_hardswish_cuda(torch::Tensor input);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int num_groups, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['swish_hardswish_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)

    def forward(self, x):
        x = custom_ops.swish_hardswish_cuda(x)
        x = custom_ops.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups, self.group_norm.eps)
        return x