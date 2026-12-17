import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + Swish + GroupNorm + HardSwish
source = """
#include <torch/extension.h>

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
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void fused_conv_transpose_swish_groupnorm_hardswish_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int D, int H, int W,
    int M, int K, int KD, KH, KW,
    float eps, int groups, int G, int GD, GH, GW, int GDH, GWH, GWH_KD
) {
    int n = blockIdx.x / G;
    int g = blockIdx.x % G;
    int c_start = g * C / groups;
    int C_group = C / groups;

    float sum = 0.0f;
    float sum_sq = 0.0f;

    for (int kd = threadIdx.x; kd < KD; kd += blockDim.x) {
        for (int kh = threadIdx.y; kh < KH; kh += blockDim.y) {
            for (int kw = threadIdx.z; kw < KW; kw += blockDim.z) {
                int input_idx = n * C * D * H * W + (c_start + threadIdx.sx) * D * H * W + 
                                (threadIdx.sy + kd) * H * W + (threadIdx.sy + kh) * W + (threadIdx.sx + kw);
                if (input_idx >= N * C * D * H * W) break;
                float val = input[input_idx];
                sum += val;
                sum_sq += val * val;
            }
        }
    }

    sum = block_reduce_sum(sum);
    sum_sq = block_reduce_sum(sum_sq);

    float mean = sum / (C_group * KD * KH * KW);
    float variance = (sum_sq / (C_group * KD * KH * KW) - mean * mean) + eps;
    float inv_std = rsqrtf(variance);

    for (int kd = threadIdx.x; kd < KD; kd += blockDim.x) {
        for (int kh = threadIdx.y; kh < KH; kh += blockDim.y) {
            for (int kw = threadIdx.z; kw < KW; kw += blockDim.z) {
                int input_idx = n * C * D * H * W + (c_start + threadIdx.sx) * D * H * W + 
                                (threadIdx.sy + kd) * H * W + (threadIdx.sy + kh) * W + (threadIdx.sx + kw);
                if (input_idx >= N * C * D * H * W) break;
                float val = input[input_idx];
                float normalized = (val - mean) * inv_std;

                // Swish (x * sigmoid(x))
                float swish = normalized * sigmoidf(normalized);

                // HardSwish: linear(x) * clamp(x + 3, 0, 6)
                float hardswish = swish * fmaxf(0.0f, fminf(fmaxf(swish + 3.0f, 0.0f), 6.0f)) / 6.0f;

                int output_idx = n * C * GDH * GWH + (c_start + threadIdx.sx) * GDH * GWH + 
                                 (kd * GH + kh) * GWH + (kw * GW + threadIdx.sx);
                output[output_idx] = hardswish;
            }
        }
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                             int groups, float eps) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int M = weight.size(0);
    int K = weight.size(1);
    int KD = weight.size(2);
    int KH = weight.size(3);
    int KW = weight.size(4);

    int G = groups;
    int GD = M / G;
    int GH = D / KD;
    int GW = H / KH;
    int GWH = GH * GW;
    int GWH_KD = GWH * KD;

    torch::Tensor output = torch::empty({N, M, GD, GH, GW}, input.options());

    dim3 grid(N * G);
    dim3 block(16, 16, 1);

    fused_conv_transpose_swish_groupnorm_hardswish_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        M, K, KD, KH, KW,
        eps, groups, G, GD, GH, GW, GWH, GWH_KD
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, 
                             int groups, float eps);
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.tensor([]),
            self.group_norm.num_groups,
            self.group_norm.eps
        )