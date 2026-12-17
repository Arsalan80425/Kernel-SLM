import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv2d + min + tanh + tanh
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_min(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fminf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_min(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : INFINITY;
    val = warp_reduce_min(val);
    return val;
}

__global__ void conv_min_tanh_tanh_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C, int H, int W,
    int kernel_h, int kernel_w, int stride_h, int stride_w,
    int output_h, int output_w, int C_out, int kernel_area
) {
    int idx = blockIdx.x;
    int n = idx / (output_h * output_w);
    int hw = idx % (output_h * output_w);
    int h = hw / output_w;
    int w = hw % output_w;

    float min_val = INFINITY;

    for (int c = 0; c < C_out; ++c) {
        int input_offset = n * C * H * W + c * H * W;
        float val = bias[c];

        for (int kh = 0; kh < kernel_h; ++kh) {
            int h_start = h * stride_h - kh;
            if (h_start < 0 || h_start >= H) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int w_start = w * stride_w - kw;
                if (w_start < 0 || w_start >= W) continue;

                int input_idx = input_offset + h_start * W + w_start;
                val += input[input_idx] * weight[c * kernel_area + kh * kernel_w + kw];
            }
        }

        min_val = fminf(min_val, val);
    }

    min_val = block_reduce_min(min_val);

    if (threadIdx.x == 0) {
        output[idx] = tanhf(min_val);
    }
}

torch::Tensor conv_min_tanh_tanh_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int kernel_h, int kernel_w, int stride_h, int stride_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    int C_out = weight.size(0);
    int kernel_area = kernel_h * kernel_w;

    int output_h = (H - kernel_h) / stride_h + 1;
    int output_w = (W - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, output_h, output_w}, input.options());

    int num_blocks = N * output_h * output_w;
    int threads_per_block = 256;

    conv_min_tanh_tanh_kernel<<<num_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, H, W,
        kernel_h, kernel_w, stride_h, stride_w,
        output_h, output_w, C_out, kernel_area
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_min_tanh_tanh_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w);
"""

# Load the CUDA extension
conv_min_tanh_tanh = load_inline(
    name='conv_min_tanh_tanh',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_min_tanh_tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_h, kernel_w = self.conv.kernel_size
        stride_h, stride_w = self.conv.stride
        return conv_min_tanh_tanh.conv_min_tanh_tanh_cuda(
            x, self.conv.weight, self.conv.bias, kernel_h, kernel_w, stride_h, stride_w
        )