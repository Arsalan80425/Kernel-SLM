import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose2d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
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

__global__ void conv_transpose2d_kernel(
    const float* input,
    float* output,
    int input_channels,
    int output_channels,
    int input_height,
    int input_width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int batch_idx = blockIdx.x / output_channels;
    int channel_idx = blockIdx.x % output_channels;

    int output_h = (input_h - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int output_w = (input_w - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    int output_idx = batch_idx * output_channels * output_h * output_w + channel_idx * output_h * output_w;
    int input_idx = batch_idx * input_channels * input_h * input_w;

    float sum = 0.0f;

    for (int input_c = 0; input_c < input_channels; ++input_c) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_h_start = (output_h - kernel_h + 2 * padding_h - output_padding_h) / stride_h + kh;
                int input_w_start = (output_w - kernel_w + 2 * padding_w - output_padding_w) / stride_w + kw;

                if (input_h_start >= 0 && input_h_start < input_h && input_w_start >= 0 && input_w_start < input_w) {
                    sum += input[input_idx + input_c * input_h * input_w + input_h_start * input_w + input_w_start];
                }
            }
        }
    }

    output[output_idx] = block_reduce_sum(sum);
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int output_padding_h,
    int output_padding_w
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int output_h = (input_h - 1) * stride_h + kernel_h - 2 * padding_h + output_padding_h;
    int output_w = (input_w - 1) * stride_w + kernel_w - 2 * padding_w + output_padding_w;

    auto output = torch::empty({batch_size, output_channels, output_h, output_w}, input.options());

    dim3 grid(batch_size * output_channels);
    dim3 block(256);

    conv_transpose2d_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        input_channels,
        output_channels,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        output_padding_h,
        output_padding_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, int output_channels, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int output_padding_h, int output_padding_w);
"""

# Load the CUDA extension
conv_transpose2d = load_inline(
    name='conv_transpose2d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose2d.conv_transpose2d_cuda(
            x,
            self.conv_transpose2d.out_channels,
            self.conv_transpose2d.kernel_size[0],
            self.conv_transpose2d.kernel_size[1],
            self.conv_transpose2d.stride[0],
            self.conv_transpose2d.stride[1],
            self.conv_transpose2d.padding[0],
            self.conv_transpose2d.padding[1],
            self.conv_transpose2d.output_padding[0],
            self.conv_transpose2d.output_padding[1]
        )