import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + InstanceNorm + Divide
source = """
#include <torch/extension.h>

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
    return warp_reduce_max(v);
}

__global__ void conv_transpose_instance_norm_divide_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C_in, int H_in, W_in,
    int C_out, int H_out, W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    float eps
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * H_out * W_out) return;

    int n = idx / (C_out * H_out * W_out);
    int c_out = (idx / (H_out * W_out)) % C_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum_sq = 0.0f;
    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                sum_sq += input[input_idx] * input[input_idx];
            }
        }
    }

    float mean = block_reduce_max(sum_sq) / (kernel_h * kernel_w);
    float inv_std = rsqrtf(mean + eps);

    for (int kh = 0; kh < kernel_h; ++kh) {
        for (int kw = 0; kw < kernel_w; ++kw) {
            int h_in = h_in_start + kh;
            int w_in = w_in_start + kw;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C_in * H_in * W_in + c_out * H_in * W_in + h_in * W_in + w_in;
                float val = input[input_idx];
                val = (val - mean) * inv_std;
                val = val * weight[c_out] + bias[c_out];
                val /= divide_by;
                output[idx] = val;
                idx += blockDim.x * gridDim.x;
                break;
            }
        }
    }
}

torch::Tensor conv_transpose_instance_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divide_by,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;
    int H_out = (H_in + 2 * padding - output_padding) / stride + 1;
    int W_out = (W_in + 2 * padding - output_padding) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    int num_blocks = (N * C_out * H_out * W_out + 255) / 256;
    dim3 block(256);
    dim3 grid(num_blocks);

    conv_transpose_instance_norm_divide_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        kernel_h, kernel_w,
        stride, stride,
        padding, padding,
        output_padding, output_padding,
        1e-5f
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_instance_norm_divide_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float divide_by,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_instance_norm_divide_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super().__init__()
        self.conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size)
        self.divide_by = divide_by

    def forward(self, x):
        return conv_ext.conv_transpose_instance_norm_divide_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.divide_by,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.output_padding[0]
        )