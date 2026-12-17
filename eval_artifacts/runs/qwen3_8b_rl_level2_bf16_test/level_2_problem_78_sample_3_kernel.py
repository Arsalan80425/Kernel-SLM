import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose, MaxPool, and Sum operations
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__global__ void sum_kernel(const float* input, float* output, int C, int D, int H, int W) {
    const int n = blockIdx.x;
    const int c = blockIdx.y;
    const int d = blockIdx.z;
    const int h = threadIdx.x;
    const int w = threadIdx.y;

    float max_val = -INFINITY;
    for (int i = h; i < H; i += blockDim.x) {
        for (int j = w; j < W; j += blockDim.y) {
            const int idx = n * C * D * H * W + c * D * H * W + d * H * W + i * W + j;
            max_val = fmaxf(max_val, input[idx]);
        }
    }

    max_val = block_reduce_max(max_val);

    if (h == 0 && w == 0) {
        output[n * C * D * H * W + c * D * H * W + d * H * W] = max_val;
    }
}

torch::Tensor sum_cuda(torch::Tensor input) {
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    torch::Tensor output = torch::empty({input.size(0), C, D, H, W}, input.options());

    const dim3 grid(input.size(0), C, D);
    const dim3 block(32, 16);
    sum_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        C, D, H, W
    );

    return output;
}

torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int D = input.size(2);
    const int H = input.size(3);
    const int W = input.size(4);
    const int stride_d = input.stride(2);
    const int stride_h = input.stride(3);
    const int stride_w = input.stride(4);

    const int out_D = (D + stride_d - kernel_d) / stride_d;
    const int out_H = (H + stride_h - kernel_h) / stride_h;
    const int out_W = (W + stride_w - kernel_w) / stride_w;

    torch::Tensor output = torch::empty({N, C, out_D, out_H, out_W}, input.options());

    const dim3 grid(N, C, out_D);
    const dim3 block(32, 16);
    maxpool3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w
    );

    return output;
}

torch::Tensor convtranspose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                   int kernel_d, int kernel_h, int kernel_w,
                                   int stride_d, int stride_h, int stride_w,
                                   int padding_d, int padding_h, int padding_w) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);
    const int C_out = weight.size(0);
    const int D_out = (D_in + stride_d * 2 - kernel_d - 2 * padding_d) / stride_d + 1;
    const int H_out = (H_in + stride_h * 2 - kernel_h - 2 * padding_h) / stride_h + 1;
    const int W_out = (W_in + stride_w * 2 - kernel_w - 2 * padding_w) / stride_w + 1;

    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const dim3 grid(N, C_out, D_out);
    const dim3 block(16, 16);
    convtranspose3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        C_in, C_out, D_in, H_in, W_in,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor sum_cuda(torch::Tensor input);
torch::Tensor maxpool3d_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w);
torch::Tensor convtranspose3d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                                   int kernel_d, int kernel_h, int kernel_w,
                                   int stride_d, int stride_h, int stride_w,
                                   int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['sum_cuda', 'maxpool3d_cuda', 'convtranspose3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        x = custom_ops.convtranspose3d_cuda(
            x, 
            self.conv_transpose.weight, 
            self.conv_transpose.bias, 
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
        x = custom_ops.maxpool3d_cuda(x, 2, 2, 2)
        x = custom_ops.maxpool3d_cuda(x, 3, 3, 3)
        x = custom_ops.sum_cuda(x)
        return x