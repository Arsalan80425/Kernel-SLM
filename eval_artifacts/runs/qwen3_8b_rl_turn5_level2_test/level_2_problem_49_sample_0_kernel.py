import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused ConvTranspose3d + Softmax + Sigmoid
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void conv_transpose_softmax_sigmoid_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w
) {
    int batch = blockIdx.x;
    if (batch >= batch_size) return;

    int input_offset = batch * in_channels * input_depth * input_height * input_width;
    int output_offset = batch * out_channels * output_depth * output_height * output_width;

    // Compute output spatial indices
    int d = blockIdx.y;
    int h = blockIdx.z;
    int w = threadIdx.x;

    if (d >= output_depth || h >= output_height || w >= output_width) return;

    // Calculate input spatial indices for each channel
    int input_d_start = d * stride_d - padding_d - output_padding_d;
    int input_h_start = h * stride_h - padding_h - output_padding_h;
    int input_w_start = w * stride_w - padding_w - output_padding_w;

    float max_val = -INFINITY;
    for (int c = 0; c < in_channels; ++c) {
        int input_d = input_d_start + c * kernel_d;
        int input_h = input_h_start + c * kernel_h;
        int input_w = input_w_start + c * kernel_w;

        if (input_d >= 0 && input_d < input_depth &&
            input_h >= 0 && input_h < input_height &&
            input_w >= 0 && input_w < input_width) {

            int input_idx = input_offset + c * input_depth * input_height * input_width +
                            input_d * input_height * input_width +
                            input_h * input_width +
                            input_w;

            float val = input[input_idx];

            float w_val = weight[c * out_channels];
            float b_val = bias[c] if bias else 0.0f;

            val = val * w_val + b_val;
            max_val = fmaxf(max_val, val);
        }
    }

    float sum = 0.0f;
    for (int c = 0; c < in_channels; ++c) {
        int input_d = input_d_start + c * kernel_d;
        int input_h = input_h_start + c * kernel_h;
        int input_w = input_w_start + c * kernel_w;

        if (input_d >= 0 && input_d < input_depth &&
            input_h >= 0 && input_h < input_height &&
            input_w >= 0 && input_w < input_width) {

            int input_idx = input_offset + c * input_depth * input_height * input_width +
                            input_d * input_height * input_width +
                            input_h * input_width +
                            input_w;

            float val = input[input_idx];

            float w_val = weight[c * out_channels];
            float b_val = bias[c] if bias else 0.0f;

            val = val * w_val + b_val;
            sum += expf(val - max_val);
        }
    }

    float softmax = sum > 0.0f ? expf(val - max_val) / sum : 0.0f;
    float sigmoid = 1.0f / (1.0f + expf(-softmax));
    output[output_offset + out_channels * output_depth * output_height * output_width +
           d * output_height * output_width +
           h * output_width +
           w] = sigmoid;
}

torch::Tensor conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int out_channels = weight.size(0);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - 1) * stride + kernel_size - 2 * padding + output_padding;
    int output_height = (input_height - 1) * stride + kernel_size - 2 * padding + output_padding;
    int output_width = (input_width - 1) * stride + kernel_size - 2 * padding + output_padding;

    auto output = torch::empty({batch_size, out_channels, output_depth, output_height, output_width}, input.options());

    dim3 grid(batch_size, output_depth, output_height);
    dim3 block(output_width, 1, 1);

    conv_transpose_softmax_sigmoid_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        output_padding, output_padding, output_padding
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_sigmoid_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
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

    def forward(self, x):
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias if self.conv_transpose.bias is not None else torch.tensor([])
        return conv_ext.conv_transpose_softmax_sigmoid_cuda(
            x, weight, bias, self.conv_transpose.kernel_size[0],
            self.conv_transpose.stride[0], self.conv_transpose.padding[0],
            self.conv_transpose.output_padding[0]
        )