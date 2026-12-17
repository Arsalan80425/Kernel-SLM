import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + BatchNorm + Tanh + MaxPool + GroupNorm
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_sum(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* conv_weight,
    const float* conv_bias,
    const float* bn_weight,
    const float* bn_bias,
    const float* gn_weight,
    const float* gn_bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int groups,
    int num_groups,
    int C_per_group,
    int H_out, int W_out,
    int H_out_half, int W_out_half
) {
    int n = blockIdx.x / groups;
    int g = blockIdx.x % groups;
    int C = g * C_per_group;
    int C_end = C + C_per_group;

    int tid = threadIdx.x;

    // ConvTranspose + BatchNorm + Tanh
    int idx = n * out_channels * H_out * W_out + g * C_per_group * H_out * W_out;
    for (int c = C; c < C_end; c++) {
        int output_idx = idx + (c - C) * H_out * W_out;
        float sum = 0.0f;
        for (int i = 0; i < kernel_h; i++) {
            for (int j = 0; j < kernel_w; j++) {
                int input_h = i * stride_h - padding_h;
                int input_w = j * stride_w - padding_w;
                if (input_h >= 0 && input_w >= 0 && input_h < H && input_w < W) {
                    sum += input[input_idx];
                }
            }
        }
        float mean = sum / (kernel_h * kernel_w);
        float var = 0.0f;
        for (int i = 0; i < kernel_h; i++) {
            for (int j = 0; j < kernel_w; j++) {
                int input_h = i * stride_h - padding_h;
                int input_w = j * stride_w - padding_w;
                if (input_h >= 0 && input_w >= 0 && input_h < H && input_w < W) {
                    float val = input[input_idx];
                    var += (val - mean) * (val - mean);
                }
            }
        }
        var = var / (kernel_h * kernel_w) + 1e-5;
        float inv_std = rsqrtf(var);
        float bn_val = (val - mean) * inv_std * bn_weight[c] + bn_bias[c];
        output[output_idx] = tanhf(bn_val);
        output_idx += H_out * W_out;
    }

    // MaxPool
    int idx_max = n * out_channels * H_out * W_out + g * C_per_group * H_out * W_out;
    for (int c = C; c < C_end; c++) {
        int output_idx = idx_max + (c - C) * H_out * W_out;
        float max_val = -INFINITY;
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                int input_h = 2 * i + tid / W_out_half;
                int input_w = 2 * j + tid % W_out_half;
                if (input_h < H_out && input_w < W_out) {
                    max_val = fmaxf(max_val, output[output_idx + i * H_out * W_out + j * H_out * W_out]);
                }
            }
        }
        output[output_idx] = max_val;
    }

    // GroupNorm
    int idx_gn = n * out_channels * H_out * W_out + g * C_per_group * H_out * W_out;
    for (int c = C; c < C_end; c++) {
        int output_idx = idx_gn + (c - C) * H_out * W_out;
        float sum_abs = 0.0f;
        float sum_sq = 0.0f;
        for (int i = 0; i < H_out * W_out; i++) {
            sum_abs += fabsf(output[output_idx + i]);
            sum_sq += output[output_idx + i] * output[output_idx + i];
        }
        float mean = sum_abs / (H_out * W_out);
        float var = sum_sq / (H_out * W_out) - mean * mean;
        float inv_std = rsqrtf(var + 1e-5);
        for (int i = 0; i < H_out * W_out; i++) {
            output[output_idx + i] = (output[output_idx + i] - mean) * inv_std * gn_weight[c - C] + gn_bias[c - C];
        }
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int groups,
    int num_groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int out_channels = conv_weight.size(0);
    int H_out = (H - 1) * stride_h + kernel_h - padding_h;
    int W_out = (W - 1) * stride_w + kernel_w - padding_w;

    auto output = torch::empty({batch_size, out_channels, H_out, W_out}, input.options());

    dim3 grid(batch_size * groups);
    dim3 block(out_channels);

    fused_ops_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        conv_weight.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        bn_weight.data_ptr<float>(),
        bn_bias.data_ptr<float>(),
        gn_weight.data_ptr<float>(),
        gn_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        groups,
        num_groups,
        out_channels / num_groups,
        H_out, W_out,
        H_out / 2, W_out / 2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    torch::Tensor bn_weight,
    torch::Tensor bn_bias,
    torch::Tensor gn_weight,
    torch::Tensor gn_bias,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int groups,
    int num_groups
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.tanh = nn.Tanh()
        self.max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def forward(self, x):
        kernel_h = self.conv_transpose.kernel_size[0]
        kernel_w = self.conv_transpose.kernel_size[1]
        stride_h = self.conv_transpose.stride[0]
        stride_w = self.conv_transpose.stride[1]
        padding_h = self.conv_transpose.padding[0]
        padding_w = self.conv_transpose.padding[1]
        groups = self.conv_transpose.groups
        num_groups = self.group_norm.num_groups
        
        return fused_ops.fused_ops_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.group_norm.weight,
            self.group_norm.bias,
            kernel_h, kernel_w,
            stride_h, stride_w,
            padding_h, padding_w,
            groups,
            num_groups
        )