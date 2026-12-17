import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused CUDA kernel for convolution, element-wise operations, and pooling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_max(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void fused_ops_kernel(const float* input, const float* weight, const float* bias, float subtract1, float subtract2, float* output, 
                                 int N, int C, int H, int W, int kernel_h, int kernel_w, int stride_h, int stride_w) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C * H * W;
    if (idx >= total_elements) return;

    const int n = idx / (C * H * W);
    const int remainder = idx % (C * H * W);
    const int c = remainder / (H * W);
    const int hw = remainder % (H * W);
    const int h = hw / W;
    const int w = hw % W;

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int kh = 0; kh < kernel_h; ++kh) {
        const int h_start = h + kh;
        if (h_start >= H) continue;

        for (int kw = 0; kw < kernel_w; ++kw) {
            const int w_start = w + kw;
            if (w_start >= W) continue;

            const int input_idx = n * C * H * W + c * H * W + h_start * W + w_start;
            const float input_val = input[input_idx];

            const float conv_val = input_val * weight[kh * kernel_w + kw] + bias[kh * kernel_w + kw];
            const float tanh_val = tanhf(conv_val - subtract1);
            const float final_val = tanh_val - subtract2;

            max_val = fmaxf(max_val, final_val);
            sum_val += final_val;
        }
    }

    const float avg_val = sum_val / (kernel_h * kernel_w);
    const float normalized_val = avg_val / max_val;

    const int output_idx = n * C * H * W + c * H * W + h * W + w;
    output[output_idx] = normalized_val;
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract1, float subtract2, int kernel_h, int kernel_w, int stride_h, int stride_w) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);

    torch::Tensor output = torch::empty_like(input);
    const int total_elements = N * C * H * W;
    const int block_size = 256;
    const int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract1,
        subtract2,
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract1, float subtract2, int kernel_h, int kernel_w, int stride_h, int stride_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        kernel_h, kernel_w = self.conv.weight.shape[2:]
        stride_h, stride_w = self.conv.stride
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.subtract1_value,
            self.subtract2_value,
            kernel_h,
            kernel_w,
            stride_h,
            stride_w
        )