import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + MaxPool3d + LogSumExp + ReLU
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void fused_ops_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int out_d, int out_h, int out_w
) {
    int idx = blockIdx.x;
    int n = idx / (out_d * out_h * out_w);
    int remainder = idx % (out_d * out_h * out_w);
    int d = remainder / (out_h * out_w);
    remainder %= (out_h * out_w);
    int h = remainder / out_w;
    int w = remainder % out_w;

    int input_d_start = d * stride_d - padding_d;
    int input_h_start = h * stride_h - padding_h;
    int input_w_start = w * stride_w - padding_w;

    float max_val = -INFINITY;

    for (int c = 0; c < C; ++c) {
        for (int kd = 0; kd < kernel_d; ++kd) {
            int input_d = input_d_start + kd;
            if (input_d < 0 || input_d >= D) continue;

            for (int kh = 0; kh < kernel_h; ++kh) {
                int input_h = input_h_start + kh;
                if (input_h < 0 || input_h >= H) continue;

                for (int kw = 0; kw < kernel_w; ++kw) {
                    int input_w = input_w_start + kw;
                    if (input_w < 0 || input_w >= W) continue;

                    int input_idx = n * C * D * H * W +
                                    c * D * H * W +
                                    input_d * H * W +
                                    input_h * W +
                                    input_w;
                    max_val = fmaxf(max_val, input[input_idx]);
                }
            }
        }
    }

    max_val = block_reduce_max(max_val);

    if (threadIdx.x == 0) {
        int output_idx = n * out_d * out_h * out_w + d * out_h * out_w + h * out_w + w;
        output[output_idx] = fmaxf(0.0f, logf(max_val));
    }
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int out_d = (D + 2 * padding_d - kernel_d) / stride_d + 1;
    int out_h = (H + 2 * padding_h - kernel_h) / stride_h + 1;
    int out_w = (W + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({N, 1, out_d, out_h, out_w}, input.options());

    int total_blocks = N * out_d * out_h * out_w;
    int threads_per_block = 256;

    fused_ops_kernel<<<total_blocks, threads_per_block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        out_d, out_h, out_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)

    def forward(self, x):
        kernel_d = self.conv.kernel_size[0]
        kernel_h = self.conv.kernel_size[1]
        kernel_w = self.conv.kernel_size[2]
        stride_d = self.conv.stride[0]
        stride_h = self.conv.stride[1]
        stride_w = self.conv.stride[2]
        padding_d = self.conv.padding[0]
        padding_h = self.conv.padding[1]
        padding_w = self.conv.padding[2]

        x = fused_ops.fused_ops_cuda(x, kernel_d, kernel_h, kernel_w, stride_d, stride_h, stride_w, padding_d, padding_h, padding_w)
        return x