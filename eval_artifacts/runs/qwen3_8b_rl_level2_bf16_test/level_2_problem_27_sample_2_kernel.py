```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv3D + HardSwish, GroupNorm + MeanPooling, and fused GroupNorm + MeanPooling
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__global__ void conv_hardswish_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int C_total = C * kernel_D * kernel_H * kernel_W;
    int stride = kernel_D * kernel_H * kernel_W;

    float sum = 0.0f;

    for (int c = threadIdx.x; c < C_total; c += blockDim.x) {
        int c_in = c / stride;
        int d_out = (c / (kernel_H * kernel_W)) % kernel_D;
        int h_out = (c / kernel_W) % kernel_H;
        int w_out = c % kernel_W;

        int d_in_start = d_out * stride_D;
        int h_in_start = h_out * stride_H;
        int w_in_start = w_out * stride_W;

        float val = 0.0f;
        for (int i = 0; i < kernel_D; ++i) {
            for (int j = 0; j < kernel_H; ++j) {
                for (int k = 0; k < kernel_W; ++k) {
                    int d_in = d_in_start + i;
                    int h_in = h_in_start + j;
                    int w_in = w_in_start + k;

                    if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        val += input[batch_idx * C * D * H * W + c_in * D * H * W + d_in * H * W + h_in * W + w_in];
                    }
                }
            }
        }

        val = val / (kernel_D * kernel_H * kernel_W);
        val = __fdiv_rn(val + 3.0f, 6.0f) * val;

        sum += val;
    }

    sum = warp_reduce_sum(sum);
    if (threadIdx.x == 0) {
        output[batch_idx] = sum;
    }
}

__global__ void group_norm_mean_pool_kernel(
    const float* input, float* output, const float* gamma, const float* beta,
    int N, int C, int D, int H, int W, int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W, int num_groups
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int group_idx = blockIdx.y;
    if (group_idx >= num_groups) return;

    int C_group = C / num_groups;
    int c_start = group_idx * C_group;
    int c_end = (group_idx + 1) * C_group;

    int sum_x = 0.0f;
    int sum_x2 = 0.0f;

    for (int c = threadIdx.x; c < C_group; c += blockDim.x) {
        int c_in = c_start + c;
        if (c_in >= C_end) continue;

        for (int d = threadIdx.y; d < D; d += blockDim.y) {
            for (int h = threadIdx.z; h < H; h += blockDim.z) {
                for (int w = threadIdx.w; w < W; w += blockDim.w) {
                    int idx = batch_idx * C * D * H * W + c_in * D * H * W + d * H * W + h * W + w;
                    sum_x += input[idx];
                    sum_x2 += input[idx] * input[idx];
                }
            }
        }
    }

    sum_x = warp_reduce_sum(sum_x);
    sum_x2 = warp_reduce_sum(sum_x2);

    float mean = sum_x / (D * H * W);
    float var = (sum_x2 / (D * H * W)) - (mean * mean);
    float inv_std = rsqrtf(var + 1e-5f);

    float gamma_val = gamma[c_in];
    float beta_val = beta[c_in];

    for (int c = threadIdx.x; c < C_group; c += blockDim.x) {
        int c_in = c_start + c;
        if (c_in >= C_end) continue;

        for (int d = threadIdx.y; d < D; d += blockDim.y) {
            for (int h = threadIdx.z; h < H; h += blockDim.z) {
                for (int w = threadIdx.w; w < W; w += blockDim.w) {
                    int idx = batch_idx * C * D * H * W + c_in * D * H * W + d * H * W + h * W + w;
                    float val = (input[idx] - mean) * inv_std * gamma_val + beta_val;
                    output[idx] = val;
                }
            }
        }
    }
}

torch::Tensor conv_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_D, int kernel_H, int kernel_W,
                                  int stride_D, int stride_H, int stride_W) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C, kernel_D, kernel_H, kernel_W}, input.options());

    dim3 block(256);
    dim3 grid(N);

    conv_hardswish_kernel<<<grid, block>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), N, C, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W
    );

    return output;
}

torch::Tensor group_norm_mean_pool_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                        int num_groups, int kernel_D, int kernel_H, int kernel_W,
                                        int stride_D, int stride_H, int stride_W) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C}, input.options());

    dim3 block(256, 16, 16, 1);
    dim3 grid(N, num_groups);

    group_norm_mean_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), gamma.data_ptr<float>(),
        beta.data_ptr<float>(), N, C, D, H, W, kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W, num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_hardswish_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
                                  int kernel_D, int kernel_H, int kernel_W,
                                  int stride_D, int stride_H, int stride_W);
torch::Tensor group_norm_mean_pool_cuda(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                        int num_groups, int kernel_D, int kernel_H, int kernel_W,
                                        int stride_D, int stride_H, int stride_W);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_hardswish_cuda', 'group_norm_mean_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):