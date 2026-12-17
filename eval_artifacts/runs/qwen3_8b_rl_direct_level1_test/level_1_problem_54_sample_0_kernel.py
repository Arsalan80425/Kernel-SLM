import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d and GELU CUDA kernel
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
    v = warp_reduce_max(v);
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    const int num_warps = blockDim.x / WARP_SIZE;
    v = warp_reduce_sum(v);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = v;
    }
    __syncthreads();
    v = (lane_id < num_warps) ? shm[lane_id] : 0.0f;
    v = warp_reduce_sum(v);
    return v;
}

__global__ void conv_transpose3d_gelu_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N,
    int C_in,
    int D_in,
    int H_in,
    int W_in,
    int C_out,
    int D_out,
    int H_out,
    int W_out,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    int padding_D,
    int padding_H,
    int padding_W,
    int dilation_D,
    int dilation_H,
    int dilation_W,
    bool has_bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C_out * D_out * H_out * W_out);
    int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    int d_out = (idx / (H_out * W_out)) % D_out;
    int h_out = (idx / W_out) % H_out;
    int w_out = idx % W_out;

    // Calculate input window start positions
    int d_in_start = d_out * stride_D - padding_D;
    int h_in_start = h_out * stride_H - padding_H;
    int w_in_start = w_out * stride_W - padding_W;

    // Calculate input window end positions
    int d_in_end = d_in_start + kernel_D * dilation_D;
    int h_in_end = h_in_start + kernel_H * dilation_H;
    int w_in_end = w_in_start + kernel_W * dilation_W;

    // Check if window is within bounds
    if (d_in_start < 0 || h_in_start < 0 || w_in_start < 0 ||
        d_in_end > D_in || h_in_end > H_in || w_in_end > W_in) {
        output[idx] = 0.0f;
        return;
    }

    // Calculate sum of input window
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_D; ++kd) {
        int d_in = d_in_start + kd * dilation_D;
        for (int kh = 0; kh < kernel_H; ++kh) {
            int h_in = h_in_start + kh * dilation_H;
            for (int kw = 0; kw < kernel_W; ++kw) {
                int w_in = w_in_start + kw * dilation_W;
                int input_idx = n * C_in * D_in * H_in * W_in +
                                c_in * D_in * H_in * W_in +
                                d_in * H_in * W_in +
                                h_in * W_in +
                                w_in;
                sum += input[input_idx];
            }
        }
    }

    // Apply weight and bias
    float val = sum * weight[c_out * C_in] + (has_bias ? bias[c_out] : 0.0f);

    // Apply GELU approximation
    float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));

    output[idx] = gelu;
}

torch::Tensor conv_transpose3d_gelu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_D = kernel_size;
    int kernel_H = kernel_size;
    int kernel_W = kernel_size;

    int D_out = (D_in + 2 * padding - dilation * (kernel_D - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_H - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_W - 1) - 1) / stride + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    int total_elements = N * C_out * D_out * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_transpose3d_gelu_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        C_in,
        D_in,
        H_in,
        W_in,
        C_out,
        D_out,
        H_out,
        W_out,
        kernel_D,
        kernel_H,
        kernel_W,
        stride,
        stride,
        stride,
        padding,
        padding,
        padding,
        dilation,
        dilation,
        dilation,
        bias.defined()
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_gelu_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose3d_gelu = load_inline(
    name='conv_transpose3d_gelu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose3d_gelu.conv_transpose3d_gelu_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.empty(0),
            self.conv3d.kernel_size[0],
            self.conv3d.stride[0],
            self.conv3d.padding[0],
            self.conv3d.dilation[0]
        )