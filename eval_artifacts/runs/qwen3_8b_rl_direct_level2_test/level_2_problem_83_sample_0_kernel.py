import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + GroupNorm + Min + Clamp + Dropout
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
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

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__global__ void fused_conv_groupnorm_min_clamp_dropout_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups, int C_per_group, int kernel_volume,
    float eps, float min_val, float max_val, float dropout_p
) {
    int n = blockIdx.x / (groups * C_per_group);
    int c = (blockIdx.x % (groups * C_per_group)) / C_per_group;
    int g = (blockIdx.x % (groups * C_per_group)) % C_per_group;

    if (n >= N || c >= C || g >= groups) return;

    int input_offset = n * C * D * H * W + c * D * H * W;
    int output_offset = n * C * D * H * W + c * D * H * W;

    int total_output_elements = D * H * W;
    int threads_per_block = 256;
    int blocks = (total_output_elements + threads_per_block - 1) / threads_per_block;

    for (int idx = threadIdx.x; idx < total_output_elements; idx += threads_per_block) {
        int d = idx / (H * W);
        int remainder = idx % (H * W);
        int h = remainder / W;
        int w = remainder % W;

        int start_d = d - padding_d;
        int start_h = h - padding_h;
        int start_w = w - padding_w;

        float sum = 0.0f;
        float sum_sq = 0.0f;
        int count = 0;

        for (int kd = 0; kd < kernel_d; ++kd) {
            int dd = start_d + kd * dilation_d;
            if (dd < 0 || dd >= D) continue;
            for (int kh = 0; kh < kernel_h; ++kh) {
                int dh = start_h + kh * dilation_h;
                if (dh < 0 || dh >= H) continue;
                for (int kw = 0; kw < kernel_w; ++kw) {
                    int dw = start_w + kw * dilation_w;
                    if (dw < 0 || dw >= W) continue;

                    int input_idx = input_offset + (dd * H * W + dh * W + dw);
                    float val = input[input_idx];
                    sum += val;
                    sum_sq += val * val;
                    count++;
                }
            }
        }

        if (count == 0) {
            output[output_offset + idx] = 0.0f;
        } else {
            float mean = sum / count;
            float var = (sum_sq / count) - (mean * mean);
            float inv_std = rsqrtf(var + eps);

            float conv_val = (sum * inv_std) * weight[g * C_per_group] + bias[g * C_per_group];
            conv_val = fminf(conv_val, min_val);
            conv_val = fmaxf(conv_val, max_val);

            if (curand_uniform(&local_state) > dropout_p) {
                output[output_offset + idx] = conv_val;
            } else {
                output[output_offset + idx] = 0.0f;
            }
        }
    }
}

torch::Tensor fused_conv_groupnorm_min_clamp_dropout_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    int groups, float eps, float min_val, float max_val, float dropout_p
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;

    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    int dilation_d = dilation;
    int dilation_h = dilation;
    int dilation_w = dilation;

    int C_per_group = C / groups;

    int total_blocks = N * C * groups;
    int threads_per_block = 256;

    auto output = torch::empty_like(input);

    fused_conv_groupnorm_min_clamp_dropout_kernel<<<total_blocks, threads_per_block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        groups, C_per_group, kernel_d * kernel_h * kernel_w,
        eps, min_val, max_val, dropout_p
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_groupnorm_min_clamp_dropout_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_size, int stride, int padding, int dilation,
    int groups, float eps, float min_val, float max_val, float dropout_p
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_groupnorm_min_clamp_dropout_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.norm = nn.GroupNorm(groups, out_channels)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        return fused_ops.fused_conv_groupnorm_min_clamp_dropout_cuda(
            x,
            self.norm.weight,
            self.norm.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0],
            self.norm.num_groups,
            self.norm.eps,
            self.norm.min_val,
            self.norm.max_val,
            self.dropout.p
        )