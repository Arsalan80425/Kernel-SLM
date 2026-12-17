import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA code for 3D convolution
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

__global__ void conv3d_kernel(const float* __restrict__ input, float* __restrict__ output,
                              int input_n, int input_c, int input_d, int input_h, int input_w,
                              int kernel_d, int kernel_h, int kernel_w,
                              int stride_d, int stride_h, int stride_w,
                              int padding_d, int padding_h, int padding_w,
                              int dilation_d, int dilation_h, int dilation_w,
                              int output_d, int output_h, int output_w,
                              int groups, int channels_per_group,
                              float* __restrict__ weight, float* __restrict__ bias) {

    int output_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = input_n * channels_per_group * output_d * output_h * output_w;
    if (output_idx >= total_output_elements) return;

    int n = output_idx / (channels_per_group * output_d * output_h * output_w);
    int remaining = output_idx % (channels_per_group * output_d * output_h * output_w);
    int g = remaining / (output_d * output_h * output_w);
    remaining %= (output_d * output_h * output_w);
    int d_out = remaining / (output_h * output_w);
    remaining %= (output_h * output_w);
    int h_out = remaining / output_w;
    int w_out = remaining % output_w;

    int c_in = g * channels_per_group;
    int c_out = g;
    int input_d_start = d_out * stride_d - padding_d;
    int input_h_start = h_out * stride_h - padding_h;
    int input_w_start = w_out * stride_w - padding_w;

    float max_val = -INFINITY;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d_idx = input_d_start + kd * dilation_d;
        if (input_d_idx < 0 || input_d_idx >= input_d) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_idx = input_h_start + kh * dilation_h;
            if (input_h_idx < 0 || input_h_idx >= input_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_idx = input_w_start + kw * dilation_w;
                if (input_w_idx < 0 || input_w_idx >= input_w) continue;

                int input_offset = n * input_c * input_d * input_h * input_w +
                                   c_in * input_d * input_h * input_w +
                                   input_d_idx * input_h * input_w +
                                   input_h_idx * input_w +
                                   input_w_idx;

                float val = input[input_offset];
                max_val = fmaxf(max_val, val);
            }
        }
    }

    float sum = 0.0f;
    for (int kd = 0; kd < kernel_d; ++kd) {
        int input_d_idx = input_d_start + kd * dilation_d;
        if (input_d_idx < 0 || input_d_idx >= input_d) continue;
        for (int kh = 0; kh < kernel_h; ++kh) {
            int input_h_idx = input_h_start + kh * dilation_h;
            if (input_h_idx < 0 || input_h_idx >= input_h) continue;
            for (int kw = 0; kw < kernel_w; ++kw) {
                int input_w_idx = input_w_start + kw * dilation_w;
                if (input_w_idx < 0 || input_w_idx >= input_w) continue;

                int input_offset = n * input_c * input_d * input_h * input_w +
                                   c_in * input_d * input_h * input_w +
                                   input_d_idx * input_h * input_w +
                                   input_h_idx * input_w +
                                   input_w_idx;

                float val = input[input_offset];
                sum += val;
            }
        }
    }

    float mean = sum / kernel_d / kernel_h / kernel_w;
    float inv_std = 1.0f / sqrtf(mean * mean + 1e-8);
    float x = (max_val - mean) * inv_std;

    int output_offset = n * channels_per_group * output_d * output_h * output_w +
                        c_out * output_d * output_h * output_w +
                        d_out * output_h * output_w +
                        h_out * output_w +
                        w_out;

    output[output_offset] = x;
}

torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_d = (D + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_h = (H + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int output_w = (W + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    torch::Tensor output = torch::empty({N, C, output_d, output_h, output_w}, input.options());

    int total_blocks = (N * C * output_d * output_h * output_w + 255) / 256;
    conv3d_kernel<<<total_blocks, 256>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, kernel_size, kernel_size,
        stride, stride, stride,
        padding, padding, padding,
        dilation, dilation, dilation,
        output_d, output_h, output_w,
        1, C,
        nullptr, nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor max_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Compile and load the CUDA extension
max_pool3d_cuda = load_inline(
    name='max_pool3d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.max_pool3d = nn.MaxPool3d(kernel_size, stride=stride, padding=padding, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.max_pool3d.kernel_size
        stride = self.max_pool3d.stride
        padding = self.max_pool3d.padding
        dilation = self.max_pool3d.dilation
        return max_pool3d_cuda.max_pool3d_cuda(x, kernel_size, stride, padding, dilation)