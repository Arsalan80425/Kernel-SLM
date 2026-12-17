import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused ConvTranspose3d and LeakyReLU CUDA kernel
source = """
#include <torch/extension.h>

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

__global__ void conv_transpose3d_leaky_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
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
    float negative_slope
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_elements = N * C_out * D_out * H_out * W_out;
    if (idx >= total_elements) return;

    // Calculate output dimensions
    const int n = idx / (C_out * D_out * H_out * W_out);
    const int c_out = (idx / (D_out * H_out * W_out)) % C_out;
    const int d_out = (idx / (H_out * W_out)) % D_out;
    const int h_out = (idx / W_out) % H_out;
    const int w_out = idx % W_out;

    // Calculate input window start indices
    const int d_in_start = d_out * stride_D - (kernel_D / 2);
    const int h_in_start = h_out * stride_H - (kernel_H / 2);
    const int w_in_start = w_out * stride_W - (kernel_W / 2);

    // Initialize reduction variables
    float sum = 0.0f;
    float max_val = -INFINITY;

    // Compute spatial and channel products
    for (int d_in = d_in_start; d_in <= d_in_start + kernel_D; ++d_in) {
        for (int h_in = h_in_start; h_in <= h_in_start + kernel_H; ++h_in) {
            for (int w_in = w_in_start; w_in <= w_in_start + kernel_W; ++w_in) {
                const int input_idx = n * C_in * D_in * H_in * W_in +
                                     (c_out / groups) * D_in * H_in * W_in +
                                     d_in * H_in * W_in +
                                     h_in * W_in +
                                     w_in;
                sum += input[input_idx];
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    // Apply reduction and activation
    max_val = block_reduce_max(max_val);
    sum = block_reduce_sum(sum);
    const float mean = sum / (kernel_D * kernel_H * kernel_W);
    const float normalized = (mean - max_val) / (kernel_D * kernel_H * kernel_W);
    output[idx] = normalized * weight[c_out * C_in * kernel_D * kernel_H * kernel_W] +
                  (bias ? bias[c_out] : 0.0f) +
                  (normalized > 0.0f ? normalized : normalized * negative_slope);
}

torch::Tensor conv_transpose3d_leaky_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    float negative_slope
) {
    const int N = input.size(0);
    const int C_in = input.size(1);
    const int D_in = input.size(2);
    const int H_in = input.size(3);
    const int W_in = input.size(4);

    const int C_out = weight.size(0);
    const int D_out = (D_in + 2 * (kernel_D / 2) - kernel_D) / stride_D + 1;
    const int H_out = (H_in + 2 * (kernel_H / 2) - kernel_H) / stride_H + 1;
    const int W_out = (W_in + 2 * (kernel_W / 2) - kernel_W) / stride_W + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int threads = 256;
    const int blocks = (output.numel() + threads - 1) / threads;

    conv_transpose3d_leaky_relu_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_D, kernel_H, kernel_W,
        stride_D, stride_H, stride_W,
        negative_slope
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose3d_leaky_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_D,
    int kernel_H,
    int kernel_W,
    int stride_D,
    int stride_H,
    int stride_W,
    float negative_slope
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose3d_leaky_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_D, kernel_H, kernel_W = self.conv3d.kernel_size
        stride_D, stride_H, stride_W = self.conv3d.stride
        negative_slope = self.conv3d.negative_slope if hasattr(self.conv3d, 'negative_slope') else 0.0
        return fused_ops.conv_transpose3d_leaky_relu_cuda(
            x,
            self.conv3d.weight,
            self.conv3d.bias if self.conv3d.bias is not None else torch.empty(0),
            kernel_D,
            kernel_H,
            kernel_W,
            stride_D,
            stride_H,
            stride_W,
            negative_slope
        )