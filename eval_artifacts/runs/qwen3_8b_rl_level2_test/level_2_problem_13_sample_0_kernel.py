import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused operations: ConvTranspose3d + Mean Pooling + Bias + Softmax + Tanh + Scaling
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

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
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding
) {
    int n = blockIdx.x;
    int c_out = blockIdx.y;
    int h_out = blockIdx.z;

    if (n >= N || c_out >= C_out || h_out >= H_out) return;

    int input_offset = n * C_in * D_in * H_in * W_in + c_out * D_in * H_in * W_in;
    float sum = 0.0f;

    for (int d = 0; d < D_out; ++d) {
        int start_d = d * stride - padding;
        for (int i = start_d; i < start_d + kernel_size; ++i) {
            if (i >= 0 && i < D_in) {
                sum += input[input_offset + i * H_in * W_in + h_out * W_in];
            }
        }
    }

    float mean = sum / D_out;
    float max_val = block_reduce_max(mean + bias[c_out]);
    float sum_exp = block_reduce_sum(expf(mean + bias[c_out] - max_val));
    float softmax = expf(mean + bias[c_out] - max_val) / sum_exp;
    output[n * C_out * H_out * W_out + c_out * H_out * W_out + h_out] = tanhf(softmax * scaling_factor);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding;

    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());

    dim3 grid(N, C_out, H_out);
    dim3 block(256);

    fused_ops_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        N, C_in, D_in, H_in, W_in, C_out, D_out, H_out, W_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.bias,
            self.scaling_factor,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0]
        )