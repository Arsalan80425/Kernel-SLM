import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + MaxPool3d + Softmax + Subtract + Swish + Max
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int pool_d, int pool_h, int pool_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w,
    float* subtract,
    int D_out, int H_out, int W_out
) {
    int n = blockIdx.x;
    int c = blockIdx.y;
    int d_out = blockIdx.z;

    int d_in_start = d_out * pool_stride_d - output_padding_d;
    int h_in_start = (c / D_out) * pool_stride_h;
    int w_in_start = (c % D_out) * pool_stride_w;

    float max_val = -INFINITY;
    for (int dd = d_in_start; dd < d_in_start + pool_d; ++dd) {
        for (int dh = h_in_start; dh < h_in_start + pool_h; ++dh) {
            for (int dw = w_in_start; dw < w_in_start + pool_w; ++dw) {
                int d_in = dd;
                int h_in = dh;
                int w_in = dw;
                int input_idx = n * C * D * H * W + c * D * H * W + d_in * H * W + h_in * W + w_in;
                if (input_idx >= 0 && input_idx < N * C * D * H * W) {
                    float val = input[input_idx];
                    max_val = fmaxf(max_val, val);
                }
            }
        }
    }

    float softmax_val = max_val == -INFINITY ? 0.0f : expf(max_val - max_val);
    softmax_val = block_reduce_max(softmax_val);

    int output_idx = n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out;
    output[output_idx] = (softmax_val - subtract[c]) * sigmoidf(softmax_val - subtract[c]);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor subtract,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int pool_d, int pool_h, int pool_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int D_out = (D - 1) * stride_d + output_padding_d - kernel_d + 1;
    int H_out = (H - 1) * stride_h + output_padding_h - kernel_h + 1;
    int W_out = (W - 1) * stride_w + output_padding_w - kernel_w + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    dim3 grid(N, C, D_out);
    dim3 block(256);

    fused_ops_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        output_padding_d, output_padding_h, output_padding_w,
        pool_d, pool_h, pool_w,
        pool_stride_d, pool_stride_h, pool_stride_w,
        subtract.const_data_ptr<float>(),
        D_out, H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor subtract,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int pool_d, int pool_h, int pool_w,
    int pool_stride_d, int pool_stride_h, int pool_stride_w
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv_transpose.kernel_size
        stride_d, stride_h, stride_w = self.conv_transpose.stride
        output_padding_d, output_padding_h, output_padding_w = self.conv_transpose.output_padding
        pool_d, pool_h, pool_w = self.max_pool.kernel_size
        pool_stride_d, pool_stride_h, pool_stride_w = self.max_pool.stride

        x = self.conv_transpose(x)
        x = fused_ops.fused_ops_cuda(
            x,
            self.subtract,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            output_padding_d, output_padding_h, output_padding_w,
            pool_d, pool_h, pool_w,
            pool_stride_d, pool_stride_h, pool_stride_w
        )
        return x