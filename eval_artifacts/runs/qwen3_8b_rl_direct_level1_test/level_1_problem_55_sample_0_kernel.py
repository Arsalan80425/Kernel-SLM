import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose2d and Pooling CUDA kernel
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
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_h, int output_w,
    int C_out, int kernel_h_out, int kernel_w_out,
    int stride_h_out, int stride_w_out,
    int padding_h_out, int padding_w_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * output_h * output_w) return;

    int n = idx / (C_out * output_h * output_w);
    int c_out = (idx / (output_h * output_w)) % C_out;
    int h_out = (idx / output_w) % output_h;
    int w_out = idx % output_w;

    int c_in = c_out * kernel_h_out * kernel_w_out / C_out;
    int kernel_h_in = kernel_h_out;
    int kernel_w_in = kernel_w_out;

    int h_in_start = h_out * stride_h - padding_h;
    int w_in_start = w_out * stride_w - padding_w;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_h_in; ++kh) {
        int h_in = h_in_start + kh;
        if (h_in < 0 || h_in >= H) continue;

        for (int kw = 0; kw < kernel_w_in; ++kw) {
            int w_in = w_in_start + kw;
            if (w_in < 0 || w_in >= W) continue;

            int input_idx = n * C * H * W + c_in * H * W + h_in * W + w_in;
            sum += input[input_idx];
        }
    }

    sum = block_reduce_sum(sum);

    int output_idx = n * C_out * output_h * output_w + c_out * output_h * output_w + h_out * output_w + w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int kernel_h_out, int kernel_w_out,
    int stride_h_out, int stride_w_out,
    int padding_h_out, int padding_w_out
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    int output_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C, output_h, output_w}, input.options());

    int total_elements = N * C * output_h * output_w;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_h, output_w,
        C, kernel_h_out, kernel_w_out,
        stride_h_out, stride_w_out,
        padding_h_out, padding_w_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int kernel_h_out, int kernel_w_out, int stride_h_out, int stride_w_out, int padding_h_out, int padding_w_out);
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
        kernel_h = self.conv2d.kernel_size[0]
        kernel_w = self.conv2d.kernel_size[1]
        stride_h = self.conv2d.stride[0]
        stride_w = self.conv2d.stride[1]
        padding_h = self.conv2d.padding[0]
        padding_w = self.conv2d.padding[1]
        kernel_h_out = self.conv2d.kernel_size[0]
        kernel_w_out = self.conv2d.kernel_size[1]
        stride_h_out = self.conv2d.stride[0]
        stride_w_out = self.conv2d.stride[1]
        padding_h_out = self.conv2d.padding[0]
        padding_w_out = self.conv2d.padding[1]

        return conv_transpose_pool.conv_transpose_pool_cuda(x, kernel_h, kernel_w, stride_h, stride_w, padding_h, padding_w, kernel_h_out, kernel_w_out, stride_h_out, stride_w_out, padding_h_out, padding_w_out)