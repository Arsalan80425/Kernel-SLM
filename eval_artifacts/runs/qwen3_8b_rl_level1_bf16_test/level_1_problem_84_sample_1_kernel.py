import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused depthwise Conv2d with bias and activation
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
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void depthwise_conv2d_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weights,
    float* __restrict__ output,
    int in_channels,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool has_bias,
    const float* __restrict__ bias,
    int H_in, int W_in,
    int H_out, int W_out,
    int N, int C, int H_out_flat, int W_out_flat
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Compute output indices
    int n = idx / (C * H_out * W_out);
    int rem = idx % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Input window indices
    int h_in_start = h_out * stride - padding;
    int w_in_start = w_out * stride - padding;

    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_in_start + i * dilation;
            int w_in = w_in_start + j * dilation;
            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                sum += input[n * C * H_in * W_in + c * H_in * W_in + h_in * W_in + w_in] * weights[i * kernel_size + j];
            }
        }
    }

    if (has_bias) sum += bias[c];

    output[idx] = sum;
}

torch::Tensor depthwise_conv2d_cuda(
    torch::Tensor input,
    torch::Tensor weights,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;

    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weights.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C,
        kernel_size,
        stride,
        padding,
        dilation,
        bias.defined(),
        bias.const_data_ptr<float>(),
        H_in, W_in,
        H_out, W_out,
        N, C, H_out * W_out, W_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor depthwise_conv2d_cuda(torch::Tensor input, torch::Tensor weights, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
depthwise_conv2d_ext = load_inline(
    name='depthwise_conv2d_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['depthwise_conv2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, groups=in_channels, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return depthwise_conv2d_ext.depthwise_conv2d_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([]),
            self.conv2d.kernel_size[0],
            self.conv2d.stride[0],
            self.conv2d.padding[0],
            self.conv2d.dilation[0]
        )