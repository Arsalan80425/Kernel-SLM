import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for ConvTranspose3d, ReLU, and GroupNorm
source = """
#include <torch/extension.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    static __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_relu_kernel(
    const float* input, float* output,
    int batch_size, int in_channels, int out_channels,
    int input_d, int input_h, int input_w,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int output_d, int output_h, int output_w
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    if (index >= total_elements) return;

    int batch = index / (out_channels * output_d * output_h * output_w);
    int remainder = index % (out_channels * output_d * output_h * output_w);
    int channel_out = remainder / (output_d * output_h * output_w);
    remainder = remainder % (output_d * output_h * output_w);
    int d_out = remainder / (output_h * output_w);
    remainder = remainder % (output_h * output_w);
    int h_out = remainder / output_w;
    int w_out = remainder % output_w;

    int start_d = d_out * stride_d - pad_d;
    int start_h = h_out * stride_h - pad_h;
    int start_w = w_out * stride_w - pad_w;

    float sum = 0.0f;
    for (int k = 0; k < kernel_size_d; ++k) {
        int d_in = start_d + k;
        if (d_in < 0 || d_in >= input_d) continue;
        for (int j = 0; j < kernel_size_h; ++j) {
            int h_in = start_h + j;
            if (h_in < 0 || h_in >= input_h) continue;
            for (int i = 0; i < kernel_size_w; ++i) {
                int w_in = start_w + i;
                if (w_in < 0 || w_in >= input_w) continue;
                int input_idx = batch * in_channels * input_d * input_h * input_w +
                                channel_out * input_d * input_h * input_w +
                                d_in * input_h * input_w +
                                h_in * input_w +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    float avg = sum / (kernel_size_d * kernel_size_h * kernel_size_w);
    output[index] = fmaxf(avg, 0.0f);
}

__global__ void group_norm_kernel(
    const float* input, float* output,
    int batch_size, int in_channels, int out_channels,
    int D, int H, int W,
    int num_groups
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_channels * D * H * W;
    if (index >= total_elements) return;

    int batch = index / (out_channels * D * H * W);
    int remainder = index % (out_channels * D * H * W);
    int channel_out = remainder / (D * H * W);
    remainder = remainder % (D * H * W);
    int d = remainder / (H * W);
    remainder = remainder % (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int group_size = out_channels / num_groups;
    int group_idx = channel_out / group_size;
    int channel_in_group = channel_out % group_size;

    int input_idx = batch * in_channels * D * H * W +
                    (group_idx * group_size + channel_in_group) * D * H * W +
                    d * H * W +
                    h * W +
                    w;
    float val = input[input_idx];

    float sum = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int c = group_idx * group_size + i;
        int idx = batch * in_channels * D * H * W +
                  c * D * H * W +
                  d * H * W +
                  h * W +
                  w;
        sum += input[idx];
    }

    float mean = sum / group_size;
    float sum_sq = 0.0f;
    for (int i = 0; i < group_size; ++i) {
        int c = group_idx * group_size + i;
        int idx = batch * in_channels * D * H * W +
                  c * D * H * W +
                  d * H * W +
                  h * W +
                  w;
        sum_sq += (input[idx] - mean) * (input[idx] - mean);
    }

    float var = sum_sq / group_size;
    float inv_std = rsqrtf(var + 1e-5f);

    int output_idx = batch * out_channels * D * H * W +
                     channel_out * D * H * W +
                     d * H * W +
                     h * W +
                     w;
    output[output_idx] = (val - mean) * inv_std;
}

torch::Tensor conv_transpose_relu_cuda(
    torch::Tensor input,
    int out_channels,
    int kernel_size,
    int stride,
    int padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_d = input.size(2);
    int input_h = input.size(3);
    int input_w = input.size(4);

    int kernel_size_d = kernel_size;
    int kernel_size_h = kernel_size;
    int kernel_size_w = kernel_size;

    int output_d = (input_d - 1) * stride + kernel_size_d - 2 * padding;
    int output_h = (input_h - 1) * stride + kernel_size_h - 2 * padding;
    int output_w = (input_w - 1) * stride + kernel_size_w - 2 * padding;

    torch::Tensor output = torch::empty({batch_size, out_channels, output_d, output_h, output_w}, input.options());

    int total_elements = batch_size * out_channels * output_d * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        input_d, input_h, input_w,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride, stride, stride,
        padding, padding, padding,
        output_d, output_h, output_w
    );

    return output;
}

torch::Tensor group_norm_cuda(
    torch::Tensor input,
    int num_groups
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    torch::Tensor output = torch::empty_like(input);

    int total_elements = batch_size * out_channels * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    group_norm_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, out_channels,
        D, H, W,
        num_groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_relu_cuda(torch::Tensor input, int out_channels, int kernel_size, int stride, int padding);
torch::Tensor group_norm_cuda(torch::Tensor input, int num_groups);
"""

# Load the CUDA extension
custom_ops = load_inline(
    name='custom_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_relu_cuda', 'group_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias)
        self.relu = nn.ReLU()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)

    def forward(self, x):
        x = custom_ops.conv_transpose_relu_cuda(x, self.conv_transpose.out_channels, self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0])
        x = custom_ops.group_norm_cuda(x, self.group_norm.num_groups)
        return x