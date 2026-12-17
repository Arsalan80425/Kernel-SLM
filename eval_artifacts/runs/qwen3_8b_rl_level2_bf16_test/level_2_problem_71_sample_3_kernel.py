import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose + Div + LeakyReLU
source = """
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAException.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask /= 2) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, mask));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_max(float val) {
    const int num_warps = blockDim.x / WARP_SIZE;
    val = warp_reduce_max(val);
    __shared__ float shm[32];
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    if (lane_id == 0) {
        shm[warp_id] = val;
    }
    __syncthreads();
    val = warp_reduce_max((lane_id < num_warps) ? shm[lane_id] : -INFINITY);
    return val;
}

__global__ void conv_div_leaky_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int divisor,
    int stride_h, int stride_w,
    int kernel_h, int kernel_w,
    int input_h, int input_w,
    int output_h, int output_w,
    int channels_in, int channels_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = channels_out * output_h * output_w;
    if (idx >= total_elements) return;

    // Calculate output indices
    int c_out = idx / (output_h * output_w);
    int hw = idx % (output_h * output_w);
    int h_out = hw / output_w;
    int w_out = hw % output_w;

    // Calculate input window
    int h_start = h_out * stride_h - (kernel_h - 1) / 2;
    int w_start = w_out * stride_w - (kernel_w - 1) / 2;

    // Find valid input window
    int max_h = min(input_h, h_start + kernel_h);
    int max_w = min(input_w, w_start + kernel_w);
    h_start = max(h_start, 0);
    w_start = max(w_start, 0);

    float max_val = -INFINITY;
    for (int h = h_start; h < max_h; ++h) {
        for (int w = w_start; w < max_w; ++w) {
            int input_idx = (c_out * input_h * input_w + h * input_w + w);
            float val = input[input_idx];
            max_val = fmaxf(max_val, val);
        }
    }

    float sum = 0.0f;
    for (int h = h_start; h < max_h; ++h) {
        for (int w = w_start; w < max_w; ++w) {
            int input_idx = (c_out * input_h * input_w + h * input_w + w);
            sum += input[input_idx];
        }
    }

    float mean = sum / (max_h - h_start) / (max_w - w_start);
    float result = mean / divisor;

    if (result > 0.0f) {
        result = result;
    } else {
        result = 0.01f * result;
    }

    output[idx] = result;
}

torch::Tensor fused_conv_div_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int divisor,
    int stride_h, int stride_w,
    int kernel_h, int kernel_w
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1D");

    int batch_size = input.size(0);
    int channels_in = input.size(1);
    int input_h = input.size(2);
    int input_w = input.size(3);

    int channels_out = weight.size(0);
    int kernel_h = weight.size(2);
    int kernel_w = weight.size(3);

    int output_h = (input_h + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_w = (input_w + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::empty({batch_size, channels_out, output_h, output_w}, input.options());

    int total_elements = output.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    conv_div_leaky_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        divisor,
        stride_h, stride_w,
        kernel_h, kernel_w,
        input_h, input_w,
        output_h, output_w,
        channels_in, channels_out
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_div_leaky_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int divisor,
    int stride_h, int stride_w,
    int kernel_h, int kernel_w
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_div_leaky_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor

    def forward(self, x):
        return fused_ops.fused_conv_div_leaky_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.divisor,
            self.conv.stride[0],
            self.conv.stride[1],
            self.conv.kernel_size[0],
            self.conv.kernel_size[1]
        )