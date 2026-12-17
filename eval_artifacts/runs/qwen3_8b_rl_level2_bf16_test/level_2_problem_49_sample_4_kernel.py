import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D ConvTranspose + Softmax + Sigmoid
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(val);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    return warp_reduce_sum(val);
}

__global__ void conv_transpose_softmax_sigmoid_kernel(
    const float *input,
    const float *weight,
    const float *bias,
    float *output,
    int batch_size,
    int in_channels,
    int out_channels,
    int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * out_channels * D_out * H_out * W_out) return;

    // Compute spatial indices
    int d_out = idx / (H_out * W_out);
    int rem = idx % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    int b = idx / (out_channels * D_out * H_out * W_out);
    int c_out = idx % (D_out * H_out * W_out) / (H_out * W_out);
    int d_out_idx = idx % (H_out * W_out) / W_out;
    int h_out_idx = idx % W_out;

    // Calculate input spatial indices
    int d_start = d_out_idx * stride_d - padding_d;
    int h_start = h_out_idx * stride_h - padding_h;
    int w_start = w_out_idx * stride_w - padding_w;

    // ConvTranspose calculation
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size_d; ++kd) {
        for (int kh = 0; kh < kernel_size_h; ++kh) {
            for (int kw = 0; kw < kernel_size_w; ++kw) {
                int d_in = d_start + kd;
                int h_in = h_start + kh;
                int w_in = w_start + kw;
                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = b * in_channels * D_in * H_in * W_in +
                                   c_in * D_in * H_in * W_in +
                                   d_in * H_in * W_in +
                                   h_in * W_in +
                                   w_in;
                    sum += input[input_idx] * weight[kd * kernel_size_h * kernel_size_w + kh * kernel_size_w + kw];
                }
            }
        }
    }

    if (bias) {
        sum += bias[c_out];
    }

    // Softmax
    float max_val = block_reduce_max(sum);
    float exp_sum = block_reduce_sum(expf(sum - max_val));
    float inv_sum = 1.0f / exp_sum;

    // Sigmoid
    output[idx] = 1.0f / (1.0f + expf((sum - max_val) * inv_sum));
}

torch::Tensor conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);
    int out_channels = weight.size(0);
    int D_out = (D_in + 2 * padding_d - output_padding_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - output_padding_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - output_padding_w) / stride_w + 1;

    auto output = torch::empty({batch_size, out_channels, D_out, H_out, W_out}, input.options());

    int num_elements = batch_size * out_channels * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;

    conv_transpose_softmax_sigmoid_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
);
"""

# Load CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_softmax_sigmoid_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(
            in_channels, out_channels, kernel_size, stride=stride, padding=padding,
            output_padding=output_padding, bias=bias
        )
        self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return conv_ext.conv_transpose_softmax_sigmoid_cuda(
            x,
            self.conv_transpose.weight,
            self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.empty(0),
            self.conv_transpose.kernel_size[0], self.conv_transpose.kernel_size[1], self.conv_transpose.kernel_size[2],
            self.conv_transpose.stride[0], self.conv_transpose.stride[1], self.conv_transpose.stride[2],
            self.conv_transpose.padding[0], self.conv_transpose.padding[1], self.conv_transpose.padding[2],
            self.conv_transpose.output_padding[0], self.conv_transpose.output_padding[1], self.conv_transpose.output_padding[2]
        )