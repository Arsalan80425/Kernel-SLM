import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Pooling + Sum operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);

    return val;
}

__global__ void fused_conv_pool_sum_kernel(
    const float* input,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int divisor,
    int bias_size, int sum_dim
) {
    int batch = blockIdx.x;
    if (batch >= N) return;

    int channels = C_in * kernel_d * kernel_h * kernel_w;
    int spatial = D_in * H_in * W_in;

    float sum = 0.0f;

    for (int c = 0; c < C_out; ++c) {
        int start_d = (c / (C_in * kernel_h * kernel_w)) % D_in;
        int start_h = (c / (C_in * kernel_w)) % H_in;
        int start_w = (c % C_in) % W_in;

        for (int dd = 0; dd < kernel_d; ++dd) {
            for (int dh = 0; dh < kernel_h; ++dh) {
                for (int dw = 0; dw < kernel_w; ++dw) {
                    int d = start_d + dd;
                    int h = start_h + dh;
                    int w = start_w + dw;

                    if (d >= D_in || h >= H_in || w >= W_in) continue;

                    int input_idx = batch * C_in * D_in * H_in * W_in +
                                    c * D_in * H_in * W_in +
                                    d * H_in * W_in +
                                    h * W_in +
                                    w;

                    sum += input[input_idx] / divisor;
                }
            }
        }
    }

    sum += (sum_dim == 1) ? __ldg(bias) : 0.0f;

    sum = block_reduce_sum(sum);

    int output_idx = batch * C_out + (sum_dim == 1 ? 0 : 1);
    output[output_idx] = sum;
}

torch::Tensor fused_conv_pool_sum_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int divisor,
    torch::Tensor bias,
    int sum_dim
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = C_in * kernel_d * kernel_h * kernel_w;
    int D_out = D_in / stride_d;
    int H_out = H_in / stride_h;
    int W_out = W_in / stride_w;

    auto output = torch::empty({N, C_out, 1, 1, 1}, input.options());

    int block_size = 256;
    int grid_size = N;

    fused_conv_pool_sum_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        divisor,
        C_out, sum_dim
    );

    return output.sum(dim=sum_dim);
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_sum_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int divisor, torch::Tensor bias, int sum_dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        return fused_ops.fused_conv_pool_sum_cuda(
            x,
            kernel_d,
            kernel_h,
            kernel_w,
            stride_d,
            stride_h,
            stride_w,
            self.divisor,
            self.bias,
            self.sum_dim
        )