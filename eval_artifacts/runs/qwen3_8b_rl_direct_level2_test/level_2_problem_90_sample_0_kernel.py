import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + LeakyReLU + Add + Clamp + GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(v);
}

__global__ void fused_ops_kernel(
    const float* input,
    const float* sum_tensor,
    float* output,
    int N, int C, int D, int H, int W,
    int kernel_D, int kernel_H, int kernel_W,
    int stride_D, int stride_H, int stride_W,
    int pad_D, int pad_H, int pad_W,
    int dilation_D, int dilation_H, int dilation_W
) {
    int idx = blockIdx.x;
    int n = idx / (C * D * H * W);
    int remainder = idx % (C * D * H * W);
    int c = remainder / (D * H * W);
    remainder %= (D * H * W);
    int d = remainder / (H * W);
    remainder %= (H * W);
    int h = remainder / W;
    int w = remainder % W;

    int input_d_start = d * dilation_D - pad_D;
    int input_h_start = h * dilation_H - pad_H;
    int input_w_start = w * dilation_W - pad_W;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int input_d = input_d_start + kd * dilation_D;
        if (input_d < 0 || input_d >= D) continue;
        for (int kh = 0; kh < kernel_H; ++kh) {
            int input_h = input_h_start + kh * dilation_H;
            if (input_h < 0 || input_h >= H) continue;
            for (int kw = 0; kw < kernel_W; ++kw) {
                int input_w = input_w_start + kw * dilation_W;
                if (input_w < 0 || input_w >= W) continue;
                int input_idx = n * C * D * H * W + c * D * H * W + input_d * H * W + input_h * W + input_w;
                float val = input[input_idx];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float leaky_relu_val = max_val > 0 ? max_val : 0.2f * max_val;
    float add_val = leaky_relu_val + sum_tensor[c];
    float clamp_val = fminf(fmaxf(add_val, -1.0f), 1.0f);
    float gelu_val = 0.5f * clamp_val * (1.0f + tanhf(0.7978845608f * (clamp_val + 0.044715f * clamp_val * clamp_val * clamp_val)));

    output[idx] = gelu_val;
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor sum_tensor,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;

    int stride_D = stride;
    int stride_H = stride;
    int stride_W = stride;

    int pad_D = padding;
    int pad_H = padding;
    int pad_W = padding;

    int dilation_D = dilation;
    int dilation_H = dilation;
    int dilation_W = dilation;

    int total_elements = N * C * D * H * W;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    torch::Tensor output = torch::empty_like(input);

    fused_ops_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        sum_tensor.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        pad_D, pad_H, pad_W,
        dilation_D, dilation_H, dilation_W
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor sum_tensor, int kernel_size, int stride, int padding, int dilation);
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
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.sum_tensor,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.conv.dilation[0]
        )