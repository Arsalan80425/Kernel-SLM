import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D transpose conv + mean pool + bias + softmax + tanh + scaling
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int B,
    int C,
    int D,
    int H,
    int W,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int output_D,
    int output_H,
    int output_W
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C * output_H * output_W) return;

    const int b = idx / (C * output_H * output_W);
    const int c = (idx / (output_H * output_W)) % C;
    const int h = (idx / output_W) % output_H;
    const int w = idx % output_W;

    const int input_D = D + 2 * padding_D;
    const int input_H = H + 2 * padding_H;
    const int input_W = W + 2 * padding_W;

    const int kernel_D_start = h * stride_D - padding_D;
    const int kernel_H_start = w * stride_H - padding_H;
    const int kernel_W_start = h * stride_W - padding_W;

    float max_val = -INFINITY;
    float sum = 0.0f;

    for (int kd = 0; kd < kernel_D; ++kd) {
        const int input_d = kernel_D_start + kd;
        if (input_d < 0 || input_d >= input_D) continue;

        for (int kh = 0; kh < kernel_H; ++kh) {
            const int input_h = kernel_H_start + kh;
            if (input_h < 0 || input_h >= input_H) continue;

            for (int kw = 0; kw < kernel_W; ++kw) {
                const int input_w = kernel_W_start + kw;
                if (input_w < 0 || input_w >= input_W) continue;

                const int input_idx = b * C * input_D * input_H * input_W +
                                      c * input_D * input_H * input_W +
                                      input_d * input_H * input_W +
                                      input_h * input_W +
                                      input_w;

                const float val = input[input_idx];
                max_val = fmaxf(max_val, val);
                sum += val;
            }
        }
    }

    const float mean_val = sum / kernel_D;
    const float max_val = block_reduce_max(max_val);
    const float softmax_val = (mean_val - max_val) * expf(bias[c]);

    const float final_val = tanhf(softmax_val) * scaling_factor;
    output[idx] = final_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W
) {
    const int B = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);

    const int output_D = (D - kernel_D + 2 * padding_D) / stride_D + 1;
    const int output_H = (H - kernel_H + 2 * padding_H) / stride_H + 1;
    const int output_W = (W - kernel_W + 2 * padding_W) / stride_W + 1;

    auto output = torch::empty({B, C, 1, output_H, output_W}, input.options());

    const int num_elements = B * C * output_H * output_W;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        B,
        C,
        D,
        H,
        W,
        kernel_D,
        kernel_H,
        kernel_W,
        stride_D,
        stride_H,
        stride_W,
        padding_D,
        padding_H,
        padding_W,
        output_D,
        output_H,
        output_W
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
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W
);
"""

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
            self.conv_transpose.kernel_size[1],
            self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0],
            self.conv_transpose.stride[1],
            self.conv_transpose.stride[2],
            self.conv_transpose.padding[0],
            self.conv_transpose.padding[1],
            self.conv_transpose.padding[2]
        )