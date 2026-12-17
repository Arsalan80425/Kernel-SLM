import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose2d and Pooling CUDA kernel
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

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
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding, int dilation,
    int output_H, int output_W,
    int C_out, int kernel_H, int kernel_W,
    int stride_H, int stride_W,
    int padding_H, int padding_W,
    int dilation_H, int dilation_W
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * output_H * output_W) return;

    int n = idx / (C_out * output_H * output_W);
    int c_out = (idx / (output_H * output_W)) % C_out;
    int h_out = (idx / output_W) % output_H;
    int w_out = idx % output_W;

    int c_in = c_out / groups;
    int c_out_group = c_out % groups;

    int start_h = h_out * stride_H - padding_H;
    int start_w = w_out * stride_W - padding_W;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_H; ++kh) {
        int h_in = start_h + kh * dilation_H;
        if (h_in < 0 || h_in >= H) continue;

        for (int kw = 0; kw < kernel_W; ++kw) {
            int w_in = start_w + kw * dilation_W;
            if (w_in < 0 || w_in >= W) continue;

            int input_idx = n * C * H * W + c_in * H * W + h_in * W + w_in;
            sum += input[input_idx];
        }
    }

    sum = block_reduce_sum(sum);

    int output_idx = n * C_out * output_H * output_W + c_out * output_H * output_W + h_out * output_W + w_out;
    output[output_idx] = sum / (kernel_H * kernel_W);
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int kernel_H = kernel_size;
    int kernel_W = kernel_size;
    int stride_H = stride;
    int stride_W = stride;
    int padding_H = padding;
    int padding_W = padding;
    int dilation_H = dilation;
    int dilation_W = dilation;

    int output_H = (H + 2 * padding_H - dilation_H * (kernel_H - 1) - 1) / stride_H + 1;
    int output_W = (W + 2 * padding_W - dilation_W * (kernel_W - 1) - 1) / stride_W + 1;

    auto output = torch::empty({N, C, output_H, output_W}, input.options());

    int total_elements = N * C * output_H * output_W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding, dilation,
        output_H, output_W,
        C, kernel_H, kernel_W,
        stride_H, stride_W,
        padding_H, padding_W,
        dilation_H, dilation_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation, int groups);
"""

# Load the CUDA extension
conv_transpose_pool = load_inline(
    name='conv_transpose_pool',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_pool.conv_transpose_pool_cuda(x, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.dilation[0], self.conv2d.groups)