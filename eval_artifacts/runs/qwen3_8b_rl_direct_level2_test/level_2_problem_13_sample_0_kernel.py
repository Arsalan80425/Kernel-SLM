import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, Mean Pooling, Bias Add, Softmax, Tanh, and Scaling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float scaling_factor,
    float* output,
    int B, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_d, int output_h, int output_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * output_d * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate 5D indices
    int b = idx / (C * output_d * output_h * output_w);
    int remainder = idx % (C * output_d * output_h * output_w);
    int c = remainder / (output_d * output_h * output_w);
    remainder %= (output_d * output_h * output_w);
    int od = remainder / (output_h * output_w);
    remainder %= (output_h * output_w);
    int oh = remainder / output_w;
    int ow = remainder % output_w;

    // Calculate input window
    int id_start = od * stride_d - padding_d;
    int ih_start = oh * stride_h - padding_h;
    int iw_start = ow * stride_w - padding_w;

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int id = id_start + kd;
        if (id < 0 || id >= D) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int ih = ih_start + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int iw = iw_start + kw;
                if (iw < 0 || iw >= W) continue;

                int input_idx = b * C * D * H * W +
                                c * D * H * W +
                                id * H * W +
                                ih * W +
                                iw;
                sum += input[input_idx];
            }
        }
    }

    // Warp-level reduction
    float warp_sum = warp_reduce_sum(sum);

    // Block-level reduction
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    if (lane == 0) {
        shared[wid] = warp_sum;
    }
    __syncthreads();

    if (wid == 0) {
        warp_sum = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
        warp_sum = warp_reduce_sum(warp_sum);
        if (lane == 0) {
            shared[0] = warp_sum;
        }
    }
    __syncthreads();

    float mean = (threadIdx.x == 0) ? shared[0] : 0.0f;

    // Apply bias and scaling
    float val = (mean + bias[c]) * scaling_factor;

    // Compute softmax
    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        max_val = fmaxf(max_val, val + weight[i * C] * mean);
    }
    max_val = warp_reduce_sum(max_val);

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        sum_exp += expf(val + weight[i * C] * mean - max_val);
    }
    sum_exp = warp_reduce_sum(sum_exp);

    val = expf(val + weight[c * C] * mean - max_val) / sum_exp;

    // Write output
    int output_idx = b * C * output_d * output_h * output_w +
                     c * output_d * output_h * output_w +
                     od * output_h * output_w +
                     oh * output_w +
                     ow;
    output[output_idx] = val;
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
    int B = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_d = (D - 1) * stride + kernel_size - 2 * padding;
    int output_h = (H - 1) * stride + kernel_size - 2 * padding;
    int output_w = (W - 1) * stride + kernel_size - 2 * padding;

    auto output = torch::empty({B, C, output_d, output_h, output_w}, input.options());

    int total_elements = B * C * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        scaling_factor,
        output.mutable_data_ptr<float>(),
        B, C, D, H, W,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        output_d, output_h, output_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor, int kernel_size, int stride, int padding);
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