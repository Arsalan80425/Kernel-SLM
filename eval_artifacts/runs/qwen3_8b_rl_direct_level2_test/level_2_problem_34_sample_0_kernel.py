import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d, LayerNorm, GELU, and scaling
source = """
#include <torch/extension.h>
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void conv_transpose_layer_norm_gelu_scale_kernel(
    const float* input, float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float eps, float scaling_factor,
    int out_channels
) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    int input_d = batch_idx * C * D * H * W;
    int input_h = input_d + C * D * H * W;
    int input_w = input_h + C * D * H * W;

    int output_d = batch_idx * out_channels * (2 * D - 1) * (2 * H - 1) * (2 * W - 1);
    int output_h = output_d + out_channels * (2 * D - 1) * (2 * H - 1) * (2 * W - 1);
    int output_w = output_h + out_channels * (2 * D - 1) * (2 * H - 1) * (2 * W - 1);

    float max_val = -INFINITY;
    float sum_val = 0.0f;

    for (int c = 0; c < C; ++c) {
        for (int od = 0; od < 2 * D - 1; ++od) {
            for (int oh = 0; oh < 2 * H - 1; ++oh) {
                for (int ow = 0; ow < 2 * W - 1; ++ow) {
                    int input_d_in = od - padding_d;
                    int input_h_in = oh - padding_h;
                    int input_w_in = ow - padding_w;

                    if (input_d_in >= 0 && input_d_in < D && input_h_in >= 0 && input_h_in < H && input_w_in >= 0 && input_w_in < W) {
                        int input_idx = input_d + c * D * H * W + input_d_in * H * W + input_h_in * W + input_w_in;
                        float val = input[input_idx];
                        max_val = fmaxf(max_val, val);
                        sum_val += val;
                    }
                }
            }
        }
    }

    float mean = sum_val / (C * (2 * D - 1) * (2 * H - 1) * (2 * W - 1));
    float var = (block_reduce_max(max_val) - mean) * (block_reduce_max(max_val) - mean) / (C * (2 * D - 1) * (2 * H - 1) * (2 * W - 1));
    float inv_std = rsqrtf(var + eps);

    for (int c = 0; c < C; ++c) {
        for (int od = 0; od < 2 * D - 1; ++od) {
            for (int oh = 0; oh < 2 * H - 1; ++oh) {
                for (int ow = 0; ow < 2 * W - 1; ++ow) {
                    int input_d_in = od - padding_d;
                    int input_h_in = oh - padding_h;
                    int input_w_in = ow - padding_w;

                    if (input_d_in >= 0 && input_d_in < D && input_h_in >= 0 && input_h_in < H && input_w_in >= 0 && input_w_in < W) {
                        int input_idx = input_d + c * D * H * W + input_d_in * H * W + input_h_in * W + input_w_in;
                        float val = input[input_idx];
                        float normalized = (val - mean) * inv_std;
                        float gelu = 0.5f * normalized * (1.0f + tanhf(0.7978845608f * (normalized + 0.044715f * normalized * normalized * normalized)));
                        output[output_idx] = gelu * scaling_factor;
                    }
                }
            }
        }
    }
}

torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    float eps,
    float scaling_factor,
    int out_channels
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_d = 2 * D - 1;
    int output_h = 2 * H - 1;
    int output_w = 2 * W - 1;

    auto output = torch::empty({N, out_channels, output_d, output_h, output_w}, input.options());

    int kernel_d = kernel_size;
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int stride_d = stride;
    int stride_h = stride;
    int stride_w = stride;
    int padding_d = padding;
    int padding_h = padding;
    int padding_w = padding;

    int block_size = 256;
    int grid_size = N;

    conv_transpose_layer_norm_gelu_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        eps, scaling_factor,
        out_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_layer_norm_gelu_scale_cuda(torch::Tensor input, int kernel_size, int stride, int padding, float eps, float scaling_factor, int out_channels);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_layer_norm_gelu_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return conv_ext.conv_transpose_layer_norm_gelu_scale_cuda(
            x,
            self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0],
            self.conv_transpose.padding[0],
            self.layer_norm.eps,
            self.scaling_factor,
            self.conv_transpose.out_channels
        )