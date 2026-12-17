import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + Mul + InstanceNorm3d + Clamp + Mul + Max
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

__global__ void conv_mul_instnorm_clamp_mul_max_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    float clamp_min, float clamp_max,
    int multiplier_channels, int multiplier_depth, int multiplier_height, int multiplier_width
) {
    int n = blockIdx.x;
    if (n >= N) return;

    int c = blockIdx.y;
    if (c >= C) return;

    int d_start = blockIdx.z;
    if (d_start >= D) return;

    int d_end = d_start + kernel_d;
    if (d_end > D) d_end = D;

    int h_start = threadIdx.x;
    int w_start = threadIdx.y;

    float max_val = -INFINITY;

    for (int d = d_start; d < d_end; ++d) {
        int input_d_start = d * stride_d - pad_d;
        int input_d_end = input_d_start + kernel_d * dilation_d;
        if (input_d_start < 0) input_d_start += dilation_d;
        if (input_d_end > D) input_d_end -= dilation_d;

        for (int h = h_start; h < H; h += blockDim.x) {
            int input_h_start = h * stride_h - pad_h;
            int input_h_end = input_h_start + kernel_h * dilation_h;
            if (input_h_start < 0) input_h_start += dilation_h;
            if (input_h_end > H) input_h_end -= dilation_h;

            for (int w = w_start; w < W; w += blockDim.y) {
                int input_w_start = w * stride_w - pad_w;
                int input_w_end = input_w_start + kernel_w * dilation_w;
                if (input_w_start < 0) input_w_start += dilation_w;
                if (input_w_end > W) input_w_end -= dilation_w;

                float sum = 0.0f;
                for (int kd = 0; kd < kernel_d; ++kd) {
                    int input_d = input_d_start + kd * dilation_d;
                    if (input_d < 0 || input_d >= D) continue;

                    for (int kh = 0; kh < kernel_h; ++kh) {
                        int input_h = input_h_start + kh * dilation_h;
                        if (input_h < 0 || input_h >= H) continue;

                        for (int kw = 0; kw < kernel_w; ++kw) {
                            int input_w = input_w_start + kw * dilation_w;
                            if (input_w < 0 || input_w >= W) continue;

                            int input_idx = n * C * D * H * W +
                                            c * D * H * W +
                                            input_d * H * W +
                                            input_h * W +
                                            input_w;
                            sum += input[input_idx];
                        }
                    }
                }

                float mean = sum / (kernel_d * kernel_h * kernel_w);
                float var = 0.0f;
                for (int kd = 0; kd < kernel_d; ++kd) {
                    int input_d = input_d_start + kd * dilation_d;
                    if (input_d < 0 || input_d >= D) continue;

                    for (int kh = 0; kh < kernel_h; ++kh) {
                        int input_h = input_h_start + kh * dilation_h;
                        if (input_h < 0 || input_h >= H) continue;

                        for (int kw = 0; kw < kernel_w; ++kw) {
                            int input_w = input_w_start + kw * dilation_w;
                            if (input_w < 0 || input_w >= W) continue;

                            int input_idx = n * C * D * H * W +
                                            c * D * H * W +
                                            input_d * H * W +
                                            input_h * W +
                                            input_w;
                            var += (input[input_idx] - mean) * (input[input_idx] - mean);
                        }
                    }
                }

                var /= (kernel_d * kernel_h * kernel_w);
                float inv_std = 1.0f / sqrtf(var + 1e-5);

                float val = (sum * inv_std + bias[c]) * weight[c] * multiplier[c];

                val = fmaxf(clamp_min, fminf(val, clamp_max));
                max_val = fmaxf(max_val, val);
            }
        }
    }

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        int output_idx = n * C * D * H * W +
                         c * D * H * W +
                         d_start * H * W +
                         h_start * W +
                         w_start;
        output[output_idx] = max_val;
    }
}

torch::Tensor conv_mul_instnorm_clamp_mul_max_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    float clamp_min, float clamp_max
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int multiplier_channels = weight.size(0);
    int multiplier_depth = weight.size(1);
    int multiplier_height = weight.size(2);
    int multiplier_width = weight.size(3);

    auto output = torch::empty({N, C, D, H, W}, input.options());

    dim3 grid(N, C, D);
    dim3 block(32, 16);

    conv_mul_instnorm_clamp_mul_max_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        pad_d, pad_h, pad_w,
        dilation_d, dilation_h, dilation_w,
        clamp_min, clamp_max,
        multiplier_channels, multiplier_depth, multiplier_height, multiplier_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_mul_instnorm_clamp_mul_max_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    float clamp_min, float clamp_max
);
"""

# Load the CUDA extension
conv_mul_instnorm_clamp_mul_max = load_inline(
    name='conv_mul_instnorm_clamp_mul_max',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_mul_instnorm_clamp_mul_max_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.instance_norm = nn.InstanceNorm3d(out_channels)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        pad_d, pad_h, pad_w = self.conv.padding
        dilation_d, dilation_h, dilation_w = self.conv.dilation

        return conv_mul_instnorm_clamp_mul_max_cuda(
            x,
            self.multiplier,
            self.instance_norm.bias,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            pad_d, pad_h, pad_w,
            dilation_d, dilation_h, dilation_w,
            self.clamp_min, self.clamp_max
        )