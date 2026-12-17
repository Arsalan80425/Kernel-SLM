import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused logsumexp and ReLU kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void logsumexp_relu_kernel(const float* input, float* output, int C, int D, int H, int W) {
    const int batch = blockIdx.x;
    const int c = blockIdx.y;
    const int d = blockIdx.z;
    const int h = threadIdx.x;
    const int w = threadIdx.y;

    float max_val = -INFINITY;
    for (int i = h; i < H; i += blockDim.x) {
        for (int j = w; j < W; j += blockDim.y) {
            const int idx = (batch * C + c) * D * H * W + d * H * W + i * W + j;
            max_val = fmaxf(max_val, input[idx]);
        }
    }
    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int i = h; i < H; i += blockDim.x) {
        for (int j = w; j < W; j += blockDim.y) {
            const int idx = (batch * C + c) * D * H * W + d * H * W + i * W + j;
            sum += expf(input[idx] - max_val);
        }
    }
    sum = block_reduce_sum(sum);
    const float log_sum = (sum == 0.0f) ? -INFINITY : logf(sum) + max_val;
    const float relu_val = fmaxf(log_sum, 0.0f);
    output[batch * C * D * H * W + c * D * H * W + d * H * W + h * W + w] = relu_val;
}

torch::Tensor fused_logsumexp_relu_cuda(torch::Tensor input) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    torch::Tensor output = torch::empty({N, 1, D, H, W}, input.options());
    const dim3 grid(N, C, D);
    const dim3 block(32, 16);
    logsumexp_relu_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        C,
        D,
        H,
        W
    );
    return output;
}

__global__ void max_pool3d_kernel(const float* input, float* output, int N, int C, int D_in, int H_in, int W_in, int D_out, int H_out, int W_out) {
    const int idx = blockIdx.x;
    const int n = idx / (C * D_out * H_out * W_out);
    const int remainder = idx % (C * D_out * H_out * W_out);
    const int c = remainder / (D_out * H_out * W_out);
    const int d_out = remainder % (D_out * H_out * W_out) / (H_out * W_out);
    const int h_out = remainder % (H_out * W_out) / W_out;
    const int w_out = remainder % W_out;

    float max_val = -INFINITY;
    for (int d_in = d_out * 2; d_in < d_out * 2 + 2; ++d_in) {
        for (int h_in = h_out * 2; h_in < h_out * 2 + 2; ++h_in) {
            for (int w_in = w_out * 2; w_in < w_out * 2 + 2; ++w_in) {
                const int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }
    output[idx] = max_val;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);
    const int D_out = D_in / 2;
    const int H_out = H_in / 2;
    const int W_out = W_in / 2;
    torch::Tensor output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    const int num_elements = N * C * D_out * H_out * W_out;
    max_pool3d_kernel<<<num_elements, 1>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in, D_out, H_out, W_out
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_logsumexp_relu_cuda(torch::Tensor input);
torch::Tensor max_pool3d_cuda(torch::Tensor input);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_logsumexp_relu_cuda', 'max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.max_pool3d_cuda(x)
        x = fused_ops.fused_logsumexp_relu_cuda(x)
        return x