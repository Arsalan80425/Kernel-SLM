import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations and group normalization
source = """
#include <torch/extension.h>
#include <cmath>

// Fused Conv + Add + Mul + Sigmoid kernel
__global__ void fused_ops_kernel(const float* input, const float* bias, const float* scale, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val += bias[idx % bias_dim];
        val *= scale[idx % scale_dim];
        output[idx] = 1.0f / (1.0f + expf(-val));
    }
}

// GroupNorm kernel
__global__ void group_norm_kernel(const float* input, float* output, const float* weight, const float* bias, 
                                  int N, int C, int H, int W, int G, float eps) {
    int group_idx = blockIdx.x;
    int group_n = group_idx / G;
    int group_g = group_idx % G;
    
    int channels_per_group = C / G;
    int c_start = group_g * channels_per_group;
    int c_end = (group_g + 1) * channels_per_group;

    float sum = 0.0f, sum_sq = 0.0f;
    
    // Compute sum and sum of squares
    for (int n = group_n; n < N; n += blockDim.x) {
        for (int c = c_start; c < c_end; c++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    int idx = n * C * H * W + c * H * W + h * W + w;
                    float val = input[idx];
                    sum += val;
                    sum_sq += val * val;
                }
            }
        }
    }

    // Block reduction for sum and sum_sq
    __shared__ float shm_sum[256], shm_sum_sq[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    if (wid == 0) {
        float sum_reduce = sum;
        for (int s = 1; s < 32; s *= 2) sum_reduce += __shfl_down_sync(0xffffffff, sum_reduce, s);
        if (lane == 0) shm_sum[wid] = sum_reduce;
    }
    __syncthreads();

    if (wid == 0) {
        float sum_reduce = sum;
        for (int s = 1; s < 32; s *= 2) sum_reduce += __shfl_down_sync(0xffffffff, sum_reduce, s);
        if (lane == 0) shm_sum[wid] = sum_reduce;
    }
    __syncthreads();

    // Compute mean and variance
    float mean = shm_sum[0] / (channels_per_group * H * W);
    float var = (shm_sum_sq[0] / (channels_per_group * H * W)) - (mean * mean);
    var = fmaxf(var, eps);

    // Normalize and apply affine
    for (int n = group_n; n < N; n += blockDim.x) {
        for (int c = c_start; c < c_end; c++) {
            for (int h = 0; h < H; h++) {
                for (int w = 0; w < W; w++) {
                    int idx = n * C * H * W + c * H * W + h * W + w;
                    float val = (input[idx] - mean) / sqrtf(var);
                    val = val * weight[c] + bias[c];
                    output[idx] = val;
                }
            }
        }
    }
}

// C++ wrappers for CUDA kernels
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale) {
    int num_elements = input.numel();
    int bias_dim = bias.size(0);
    int scale_dim = scale.size(0);
    
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}

torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int total_groups = num_groups;
    
    torch::Tensor output = torch::empty_like(input);
    const int block_size = 256;
    int grid_size = total_groups;
    
    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        N, C, H, W, num_groups, eps
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor bias, torch::Tensor scale);
torch::Tensor group_norm_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int num_groups, float eps);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        x = custom_ops.fused_ops_cuda(x, self.bias, self.scale)
        x = custom_ops.group_norm_cuda(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups, self.group_norm.eps)
        return x