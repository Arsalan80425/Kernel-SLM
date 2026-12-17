import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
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

__global__ void fused_conv_act_scale_add_max_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int input_h,
    int input_w,
    int output_h,
    int output_w,
    int channels,
    int num_elements,
    float scaling_factor
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    int n = idx / (channels * output_h * output_w);
    int remaining = idx % (channels * output_h * output_w);
    int c = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int start_h = h_out * stride_h - padding_h;
    int start_w = w_out * stride_w - padding_w;

    float max_val = -INFINITY;

    for (int i = 0; i < kernel_h; ++i) {
        for (int j = 0; j < kernel_w; ++j) {
            int h_in = start_h + i;
            int w_in = start_w + j;

            if (h_in >= 0 && h_in < input_h && w_in >= 0 && w_in < input_w) {
                int input_idx = n * channels * input_h * input_w + c * input_h * input_w + h_in * input_w + w_in;
                float val = input[input_idx] * weight[i * kernel_w + j] * scaling_factor;
                val = tanhf(val) + bias[c];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    int output_idx = n * channels * output_h * output_w + c * output_h * output_w + h_out * output_w + w_out;
    output[output_idx] = block_reduce_max(max_val);
}

torch::Tensor fused_ops_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w
) {
    int input_h = input.size(2);
    int input_w = input.size(3);
    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;
    int num_elements = input.size(0) * input.size(1) * output_h * output_w;

    torch::Tensor output = torch::empty({input.size(0), weight.size(0), output_h, output_w}, input.options());

    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;

    fused_conv_act_scale_add_max_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        input_h,
        input_w,
        output_h,
        output_w,
        weight.size(0),
        num_elements,
        1.0f  // scaling_factor
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w);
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
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.max_pool = nn.MaxPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_ops_cuda(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.kernel_size[1],
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.padding[0],
            self.conv.padding[1]
        )