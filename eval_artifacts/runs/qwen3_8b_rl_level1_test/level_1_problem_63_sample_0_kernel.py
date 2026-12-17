import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose2d + Softmax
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
    v = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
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
    v = warp_reduce_sum((lane_id < num_warps) ? shm[lane_id] : 0.0f);
    return v;
}

__global__ void conv_transpose_softmax_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int M, int N, int K,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w
) {
    const int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (output_idx >= M * N) return;

    const int i = output_idx / N;
    const int j = output_idx % N;

    const int input_start_h = i * dilation_h - padding_h;
    const int input_end_h = input_start_h + K * dilation_h;
    const int input_start_w = j * dilation_w - padding_w;
    const int input_end_w = input_start_w + K * dilation_w;

    float max_val = -INFINITY;
    for (int h = input_start_h; h < input_end_h; h += dilation_h) {
        for (int w = input_start_w; w < input_end_w; w += dilation_w) {
            if (h >= 0 && h < K && w >= 0 && w < K) {
                max_val = fmaxf(max_val, input[i * K * K + h * K + w]);
            }
        }
    }

    max_val = block_reduce_max(max_val);

    float sum = 0.0f;
    for (int h = input_start_h; h < input_end_h; h += dilation_h) {
        for (int w = input_start_w; w < input_end_w; w += dilation_w) {
            if (h >= 0 && h < K && w >= 0 && w < K) {
                sum += expf(input[i * K * K + h * K + w] - max_val);
            }
        }
    }

    sum = block_reduce_sum(sum);
    const float inv_sum = 1.0f / sum;

    const float* weight_ptr = weight + (i * K * K + h * K + w);
    float val = 0.0f;
    for (int h = input_start_h; h < input_end_h; h += dilation_h) {
        for (int w = input_start_w; w < input_end_w; w += dilation_w) {
            if (h >= 0 && h < K && w >= 0 && w < K) {
                val += expf(input[i * K * K + h * K + w] - max_val) * weight_ptr[h * K + w] * inv_sum;
            }
        }
    }

    output[output_idx] = val + (bias ? bias[i] : 0.0f);
}

torch::Tensor conv_transpose_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int M,
    int N,
    int K,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    const int output_size = M * N;
    const int threads = 256;
    const int blocks = (output_size + threads - 1) / threads;

    auto output = torch::empty_like(input);
    conv_transpose_softmax_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        M, N, K,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_softmax_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int M,
    int N,
    int K,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_channels = self.conv2d.in_channels
        out_channels = self.conv2d.out_channels
        kernel_size = self.conv2d.kernel_size[0]
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        dilation = self.conv2d.dilation[0]
        groups = self.conv2d.groups

        M = x.size(0)
        N = x.size(1)
        K = self.conv2d.kernel_size[0]

        output = conv_ext.conv_transpose_softmax_cuda(
            x,
            self.conv2d.weight,
            self.conv2d.bias if self.conv2d.bias is not None else torch.tensor([], device=x.device),
            M,
            N,
            K,
            stride,
            stride,
            padding,
            padding,
            dilation,
            dilation
        )
        return output