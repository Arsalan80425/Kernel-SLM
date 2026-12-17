import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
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
    val = warp_reduce_max(val);
    return val;
}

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

__global__ void logsumexp_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int batch = blockIdx.x;
    int c = blockIdx.y;
    int d = blockIdx.z;

    int tid = threadIdx.x;
    int num_elements = H * W;

    float max_val = -INFINITY;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = batch * N * D * H * W + c * D * H * W + d * H * W + h * W + w;
        max_val = fmaxf(max_val, input[idx]);
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = batch * N * D * H * W + c * D * H * W + d * H * W + h * W + w;
        sum += expf(input[idx] - max_val);
    }
    sum = block_reduce_sum(sum);
    float log_sum = logf(sum) + max_val;

    int output_idx = batch * N * D * H * W + c * D * H * W + d * H * W;
    output[output_idx] = log_sum;
}

__global__ void relu_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int batch = blockIdx.x;
    int c = blockIdx.y;
    int d = blockIdx.z;

    int tid = threadIdx.x;
    int num_elements = H * W;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        int h = i / W;
        int w = i % W;
        int idx = batch * N * D * H * W + c * D * H * W + d * H * W + h * W + w;
        output[idx] = fmaxf(input[idx], 0.0f);
    }
}

torch::Tensor logsumexp_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, 1, D, H, W}, input.options());

    dim3 grid(N, C, D);
    dim3 block(256);

    logsumexp_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}

torch::Tensor relu_cuda(torch::Tensor input) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);

    dim3 grid(N, C, D);
    dim3 block(256);

    relu_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor logsumexp_cuda(torch::Tensor input);
torch::Tensor relu_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['logsumexp_cuda', 'relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = self.max_pool(x)
        x = fused_ops.logsumexp_cuda(x)
        x = fused_ops.relu_cuda(x)
        return x