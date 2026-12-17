import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, activation, and pooling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        float tmp = __shfl_xor_sync(0xffffffff, val, mask);
        val = fmaxf(val, tmp);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

__global__ void fused_activation_kernel(const float* input, const float* weight, const float* bias, float subtract_value, int C, int H, int W, float* output) {
    int c = blockIdx.x;
    int h = blockIdx.y;
    int w = blockIdx.z;

    float val = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        int input_idx = (c * H * W + h * W + w) * C + i;
        val += input[input_idx] * weight[i];
    }
    val += bias[c];
    val -= subtract_value;

    // HardSwish
    float hardswish = val * fmaxf(0.0f, fminf(relu6(val + 3.0f), 6.0f)) / 6.0f;

    // Mish
    float softplus = log1pf(expf(hardswish));
    output[c * H * W + h * W + w] = hardswish * tanhf(softplus);
}

torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = C * H * W;
    fused_activation_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        subtract_value,
        C,
        H,
        W,
        output.mutable_data_ptr<float>()
    );
    return output;
}

torch::Tensor max_pool_cuda(torch::Tensor input, int kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int out_H = H / kernel_size;
    int out_W = W / kernel_size;

    auto output = torch::empty({N, C, out_H, out_W}, input.options());

    int block_size = 256;
    int grid_size = N * C * out_H * out_W;
    max_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C,
        H,
        W,
        out_H,
        out_W,
        kernel_size
    );
    return output;
}

__global__ void max_pool_kernel(const float* input, float* output, int N, int C, int H, int W, int out_H, int out_W, int kernel_size) {
    int idx = blockIdx.x;
    int n = idx / (C * out_H * out_W);
    int rem = idx % (C * out_H * out_W);
    int c = rem / (out_H * out_W);
    rem = rem % (out_H * out_W);
    int h = rem / out_W;
    int w = rem % out_W;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < kernel_size; i += blockDim.x) {
        int input_h = h * kernel_size + i;
        if (input_h < H) {
            int input_idx = n * C * H * W + c * H * W + input_h * W + w;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }
    max_val = block_reduce_max(max_val);
    output[idx] = max_val;
}
"""

cpp_src = """
torch::Tensor fused_activation_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value);
torch::Tensor max_pool_cuda(torch::Tensor input, int kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_activation_cuda', 'max_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        x = fused_ops.fused_activation_cuda(x, self.conv.weight, self.conv.bias, self.subtract_value)
        x = fused_ops.max_pool_cuda(x, self.pool.kernel_size)
        return x