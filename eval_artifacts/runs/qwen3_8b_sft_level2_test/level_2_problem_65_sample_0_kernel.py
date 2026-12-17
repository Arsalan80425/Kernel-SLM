import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv + avgpool + sigmoid + sum
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    if (warp_id == 0) {
        val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void conv_avgpool_sigmoid_sum_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N,
    int C_in,
    int H_in, W_in,
    int C_out,
    int H_k, W_k,
    int H_out, W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate 4D indices
    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Convolution + Average Pooling + Sigmoid
    float sum = 0.0f;
    for (int i = 0; i < H_k * W_k; ++i) {
        int h_in = h_out * H_k + i / W_k;
        int w_in = w_out * W_k + i % W_k;
        if (h_in >= H_in || w_in >= W_in) continue;

        int c_in_start = (c_out - 1) * C_in / C_out;
        int c_in_end = (c_out + 1) * C_in / C_out;
        for (int c_in = c_in_start; c_in < c_in_end; ++c_in) {
            int c_in_idx = c_in - c_in_start;
            int weight_idx = c_in_idx * C_out * H_k * W_k + c_out * H_k * W_k + i;
            float val = input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in];
            val = val * weight[weight_idx] + bias[c_out];
            sum += val;
        }
    }

    // Final sum reduction
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) {
        output[n] = sum;
    }
}

torch::Tensor conv_avgpool_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int H_k = weight.size(2);
    int W_k = weight.size(3);
    int H_out = (H_in - H_k) / 2 + 1;
    int W_out = (W_in - W_k) / 2 + 1;

    torch::Tensor output = torch::empty({N}, input.options());
    int total_elements = N * C_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_avgpool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_k, W_k,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_avgpool_sigmoid_sum_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_avgpool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return conv_ext.conv_avgpool_sigmoid_sum_cuda(x, self.conv.weight, self.conv.bias)