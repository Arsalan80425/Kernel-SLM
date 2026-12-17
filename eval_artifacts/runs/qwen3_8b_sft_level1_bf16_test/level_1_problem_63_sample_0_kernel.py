import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for ConvTranspose2d
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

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
    return warp_reduce_sum(val);
}

__global__ void convtranspose_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    const int num_elements = N * C * H_out * W_out;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    const int n = idx / (C * H_out * W_out);
    const int c = (idx / (H_out * W_out)) % C;
    const int h_out = (idx / W_out) % H_out;
    const int w_out = idx % W_out;

    const int c_group = c / groups;
    const int c_in_group = c % groups;

    float sum = 0.0f;

    const int h_in_start = h_out * stride - padding;
    const int w_in_start = w_out * stride - padding;

    for (int h_in = h_in_start; h_in < h_in_start + kernel_size; ++h_in) {
        const int h_in_end = h_in + kernel_size;
        for (int w_in = w_in_start; w_in < w_in_start + kernel_size; ++w_in) {
            const int h_in_end = h_in + kernel_size;
            const int w_in_end = w_in + kernel_size;

            if (h_in_end > H_in || w_in_end > W_in) break;

            const int c_in = c_in_group;
            const int c_in_group_weight = c_in_group * kernel_size * kernel_size + (h_in - h_in_start) * kernel_size + (w_in - w_in_start);
            const float* weight_ptr = weight + c_group * kernel_size * kernel_size * groups + c_in_group_weight;

            const int input_idx = n * C * H_in * W_in + c_in_group * H_in * W_in + h_in * W_in + w_in;
            sum += input[input_idx] * weight_ptr[0];
        }
    }

    const int output_idx = n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum;
}

torch::Tensor convtranspose_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int groups
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H_in = input.size(2);
    const int W_in = input.size(3);
    const int H_out = (H_in + 2 * padding - output_padding) / stride + output_padding;
    const int W_out = (W_in + 2 * padding - output_padding) / stride + output_padding;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    const int num_elements = N * C * H_out * W_out;
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    convtranspose_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_size, stride, padding, output_padding, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor convtranspose_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int output_padding, int groups);
"""

# Compile and load the CUDA extension
convtranspose_ext = load_inline(
    name='convtranspose_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['convtranspose_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return convtranspose_ext.convtranspose_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias,
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.output_padding[0],
            self.conv2d.groups
        )