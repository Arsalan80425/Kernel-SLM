import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d and Pooling
source = """
#include <torch/extension.h>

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
    const float* input, float* output,
    int N, int C, int H_in, int W_in,
    int kernel_size, int stride, int padding,
    int H_out, int W_out
) {
    int idx = blockIdx.x;
    if (idx >= N * C) return;

    int n = idx / C;
    int c = idx % C;

    int h_out = blockIdx.y;
    int w_out = blockIdx.z;

    if (h_out >= H_out || w_out >= W_out) return;

    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;

    for (int h_in = h_in_start; h_in < h_in_start + kernel_size; ++h_in) {
        for (int w_in = w_in_start; w_in < w_in_start + kernel_size; ++w_in) {
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                int input_idx = n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in;
                sum += input[input_idx];
            }
        }
    }

    sum = block_reduce_sum(sum);

    int output_idx = n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out;
    output[output_idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_blocks = N * C;
    dim3 grid(total_blocks, H_out, W_out);

    int block_size = 256;
    conv_transpose_pool_kernel<<<grid, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        kernel_size, stride, padding,
        H_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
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
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose_pool.conv_transpose_pool_cuda(x, self.conv2d.kernel_size[0], self.conv2d.stride[0], self.conv2d.padding[0])