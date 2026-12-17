import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Scale + Min
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask, WARP_SIZE));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    if (wid == 0) {
        val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
        val = warp_reduce_min(val);
    }
    return val;
}

__global__ void fused_conv_scale_min_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int B, int C_in, int H_in, W_in,
    int C_out, int H_out, W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    float scale_factor,
    int M, int N, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H_out * W_out) return;

    int b = idx / (H_out * W_out);
    int hw = idx % (H_out * W_out);
    int h = hw / W_out;
    int w = hw % W_out;

    float min_val = INFINITY;

    for (int c_out = 0; c_out < C_out; ++c_out) {
        int kernel_start_h = h * stride_h - kernel_h / 2;
        int kernel_start_w = w * stride_w - kernel_w / 2;

        float sum = 0.0f;

        for (int ch_out = 0; ch_out < K; ++ch_out) {
            int in_h_start = kernel_start_h + ch_out * stride_h;
            int in_w_start = kernel_start_w + ch_out * stride_w;

            for (int i = 0; i < kernel_h; ++i) {
                for (int j = 0; j < kernel_w; ++j) {
                    int in_h = in_h_start + i;
                    int in_w = in_w_start + j;

                    if (in_h >= 0 && in_h < H_in && in_w >= 0 && in_w < W_in) {
                        int idx_in = b * C_in * H_in * W_in + 
                                   ch_out * H_in * W_in + 
                                   in_h * W_in + in_w;
                        sum += input[idx_in] * weight[c_out * K * kernel_h * kernel_w + 
                                                   ch_out * kernel_h * kernel_w + 
                                                   i * kernel_w + j];
                    }
                }
            }
        }

        sum = sum * bias[c_out];
        sum = sum * scale_factor;

        min_val = fminf(min_val, sum);
    }

    int output_idx = b * C_out * H_out * W_out + h * W_out + w;
    output[output_idx] = min_val;
}

torch::Tensor fused_conv_scale_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scale_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
) {
    int B = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int K = weight.size(1);

    int H_out = (H_in + 2 * (kernel_h / 2) - kernel_h) / stride_h + 1;
    int W_out = (W_in + 2 * (kernel_w / 2) - kernel_w) / stride_w + 1;

    auto output = torch::empty({B, C_out, H_out, W_out}, input.options());

    int block_size = 256;
    int grid_size = B * H_out * W_out;

    fused_conv_scale_min_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        scale_factor,
        K, kernel_h, kernel_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_scale_min_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scale_factor,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_scale_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_scale_min_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.scale_factor,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1]
        )