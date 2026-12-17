import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for fused operations
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);

    return val;
}

__global__ void fused_ops_kernel(
    const float* input, const float* bias, const float* scale,
    float* output, int N, int C, int H, int W,
    int kernel_size, int stride, int padding, int dilation,
    int out_channels, int num_groups, int C_per_group
) {
    int group_idx = blockIdx.x;
    int c_start = group_idx * C_per_group;
    int c_end = c_start + C_per_group;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W * C_per_group;
    if (idx >= total_elements) return;

    // Compute input indices
    int n = idx / (H * W * C_per_group);
    int c = (idx / (H * W)) % C_per_group + c_start;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Convolution
    int out_h = (h + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int out_w = (w + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_start = h + padding - dilation * kh;
        if (h_start < 0 || h_start >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_start = w + padding - dilation * kw;
            if (w_start < 0 || w_start >= W) continue;
            int input_idx = n * C * H * W + c * H * W + h_start * W + w_start;
            sum += input[input_idx];
        }
    }
    sum /= (kernel_size * kernel_size);

    // Add bias, scale, sigmoid
    sum += bias[c];
    sum *= scale[c];
    float sigmoid_val = 1.0f / (1.0f + expf(-sum));

    // Group normalization
    __shared__ float sum_shared[256];
    __shared__ float sum_sq_shared[256];

    int tid = threadIdx.x;
    sum_shared[tid] = sigmoid_val;
    sum_sq_shared[tid] = sigmoid_val * sigmoid_val;
    __syncthreads();

    float sum_block = block_reduce_sum(sum_shared[tid]);
    float sum_sq_block = block_reduce_sum(sum_sq_shared[tid]);

    float mean = sum_block / C_per_group;
    float var = (sum_sq_block / C_per_group) - (mean * mean);

    sum_shared[tid] = (sigmoid_val - mean) / sqrtf(var + 1e-5);
    __syncthreads();

    output[idx] = sum_shared[tid];
}

__global__ void fused_ops_kernel_1d(
    const float* input, const float* bias, const float* scale,
    float* output, int N, int C, int H, int W,
    int kernel_size, int stride, int padding, int dilation,
    int out_channels, int num_groups, int C_per_group
) {
    int group_idx = blockIdx.x;
    int c_start = group_idx * C_per_group;
    int c_end = c_start + C_per_group;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H * W * C_per_group;
    if (idx >= total_elements) return;

    // Compute input indices
    int n = idx / (H * W * C_per_group);
    int c = (idx / (H * W)) % C_per_group + c_start;
    int hw = idx % (H * W);
    int h = hw / W;
    int w = hw % W;

    // Convolution
    int out_h = (h + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    int out_w = (w + 2 * padding - dilation * (kernel_size - 1)) / stride + 1;
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_start = h + padding - dilation * kh;
        if (h_start < 0 || h_start >= H) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_start = w + padding - dilation * kw;
            if (w_start < 0 || w_start >= W) continue;
            int input_idx = n * C * H * W + c * H * W + h_start * W + w_start;
            sum += input[input_idx];
        }
    }
    sum /= (kernel_size * kernel_size);

    // Add bias, scale, sigmoid
    sum += bias[c];
    sum *= scale[c];
    float sigmoid_val = 1.0f / (1.0f + expf(-sum));

    // Group normalization
    __shared__ float sum_shared[256];
    __shared__ float sum_sq_shared[256];

    int tid = threadIdx.x;
    sum_shared[tid] = sigmoid_val;
    sum_sq_shared[tid] = sigmoid_val * sigmoid_val;
    __syncthreads();

    float sum_block = block_reduce_sum(sum_shared[tid]);
    float sum_sq_block = block_reduce_sum(sum_sq_shared[tid]);

    float mean = sum_block / C_per_group;
    float var = (sum_sq_block / C_per_group) - (mean * mean);

    sum_shared[tid] = (sigmoid_val - mean) / sqrtf(var + 1e-5);
    __syncthreads();

    output[idx] = sum_shared[tid];
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor bias, torch::Tensor scale,
    int kernel_size, int stride, int padding, int dilation,
    int out_channels, int num_groups, int C_per_group
) {
    auto output = torch::empty_like(input);
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int total_groups = num_groups;
    int block_size = 256;
    int grid_size = (total_groups + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, dilation,
        out_channels, num_groups, C_per_group
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input, torch::Tensor bias, torch::Tensor scale,
    int kernel_size, int stride, int padding, int dilation,
    int out_channels, int num_groups, int C_per_group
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
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)

    def forward(self, x):
        C = self.conv.out_channels
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        num_groups = self.group_norm.num_groups
        C_per_group = self.group_norm.num_channels_per_group

        return fused_ops.fused_ops_cuda(
            x, self.bias, self.scale,
            kernel_size, stride, padding, dilation,
            C, num_groups, C_per_group
        )