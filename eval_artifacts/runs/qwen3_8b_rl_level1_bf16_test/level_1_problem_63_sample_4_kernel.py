import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for Conv2d with shared memory optimization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask, WARP_SIZE);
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

__global__ void conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int out_channels, int groups
) {
    const int idx = blockIdx.x;
    const int n = idx / out_channels;
    const int c = (idx % out_channels) * groups;
    const int h_out = (idx / out_channels) % H;
    const int w_out = idx % W;

    const int tid = threadIdx.x;
    const int input_stride = W * H;
    const int kernel_size_sq = kernel_size * kernel_size;

    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            const int input_h = h_out + i - kernel_size / 2;
            const int input_w = w_out + j - kernel_size / 2;
            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                const int input_idx = n * C * input_stride + c + input_h * W + input_w;
                sum += input[input_idx] * weight[tid * kernel_size_sq + i * kernel_size + j];
            }
        }
    }

    sum = block_reduce_sum(sum);
    output[idx] = sum * bias[tid];
}

torch::Tensor conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding
) {
    const int N = input.size(0);
    const int C = input.size(1);
    const int H = input.size(2);
    const int W = input.size(3);
    const int out_channels = weight.size(0);
    const int groups = C / out_channels;

    const int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    const int W_out = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, out_channels, H_out, W_out}, input.options());

    const int num_blocks = N * out_channels;
    const int threads_per_block = 256;

    conv2d_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        out_channels, groups
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding);
"""

# Compile and load the CUDA extension
conv2d_cuda = load_inline(
    name='conv2d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv2d_cuda.conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device),
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0]
        )