```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused conv, subtract, hardswish, maxpool, and mish
source = """
#include <torch/extension.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int mask = 16; mask > 0; mask >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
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
    for (int mask = 16; mask > 0; mask >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, mask);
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

__global__ void fused_hardswish_mish_kernel(const float* input, float* output, int S, int M, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S * M * N) return;

    int s = idx / (M * N);
    int remainder = idx % (M * N);
    int m = remainder / N;
    int n = remainder % N;

    float x = input[s * M * N + m * N + n];

    // HardSwish
    float x_clamped = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
    float hardswish = x * x_clamped / 6.0f;

    // Mish
    float softplus = log1pf(expf(hardswish));
    float mish = hardswish * tanhf(softplus);

    output[idx] = mish;
}

__global__ void fused_conv_subtract_kernel(const float* input, const float* weight, const float* bias, float subtract_value, 
                                          float* output, int batch_size, int input_channels, int height, int width,
                                          int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * input_channels * height * width) return;

    int b = idx / (input_channels * height * width);
    int remainder = idx % (input_channels * height * width);
    int c = remainder / (height * width);
    int hw = remainder % (height * width);
    int h = hw / width;
    int w = hw % width;

    float sum = 0.0f;

    for (int kh = 0; kh < kernel_size; ++kh) {
        int h_start = h + kh - padding;
        if (h_start < 0 || h_start >= height) continue;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w_start = w + kw - padding;
            if (w_start < 0 || w_start >= width) continue;

            int input_idx = (b * input_channels + c) * height * width + h_start * width + w_start;
            sum += input[input_idx];
        }
    }

    sum = block_reduce_sum(sum);

    if (threadIdx.x == 0) {
        output[idx] = (sum / (kernel_size * kernel_size) + bias[c]) * weight[c] - subtract_value;
    }
}

__global__ void maxpool_kernel(const float* input, float* output, int batch_size, int channels, int height, int width,
                               int kernel_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size * channels * (height / stride) * (width / stride)) return;

    int b = idx / (channels * (height / stride) * (width / stride));
    int remainder = idx % (channels * (height / stride) * (width / stride));
    int c = remainder / ((height / stride) * (width / stride));
    int remainder2 = remainder % ((height / stride) * (width / stride));
    int h = remainder2 / (width / stride);
    int w = remainder2 % (width / stride);

    float max_val = -INFINITY;
    for (int i = 0; i < kernel_size; ++i) {
        int h_start = h * stride + i;
        for (int j = 0; j < kernel_size; ++j) {
            int w_start = w * stride + j;
            int input_idx = (b * channels + c) * height * width + h_start * width + w_start;
            max_val = fmaxf(max_val, input[input_idx]);
        }
    }

    max_val = block_reduce_max(max_val);

    if (threadIdx.x == 0) {
        output[idx] = max_val;
    }
}

torch::Tensor fused_hardswish_mish_cuda(torch::Tensor input, float subtract_value) {
    int S = input.size(0);
    int M = input.size(1);
    int N = input.size(2) * input.size(3);
    torch::Tensor output = torch::empty_like(input);
    int num_elements = S * M * N;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_hardswish_mish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), S, M, N
    );
    return output;
}

torch::Tensor fused_conv_subtract_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, 
                                       int kernel_size, int stride, int padding) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int output_channels = weight.size(0);
    int output_h = (height + 2 * padding - kernel_size) / stride + 1;
    int output_w = (width + 2 * padding - kernel_size) / stride + 1;
    torch::Tensor output = torch::empty({batch_size, output_channels, output_h, output_w}, input.options());

    int num_elements = batch_size * input_channels * height * width;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_conv_subtract_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), subtract_value,
        output.data_ptr<float>(), batch_size, input_channels, height, width, kernel_size, stride, padding
    );
    return output;
}

torch::Tensor maxpool_cuda(torch::Tensor input, int kernel_size, int stride) {
    int batch_size = input.size(0);
    int channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);
    int output_h = (height + 2 * padding - kernel_size) / stride + 1;
    int output_w = (width + 2 * padding - kernel_size) / stride + 1;
    torch::Tensor output = torch::empty({batch_size, channels, output_h, output_w}, input.options());

    int num_elements = batch_size * channels * output_h * output_w;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    maxpool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), batch_size, channels, height, width,
        kernel_size, stride
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_hardswish_mish_cuda(torch::Tensor input, float subtract_value);
torch::Tensor fused_conv_subtract_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float subtract_value, int kernel_size, int stride, int padding);
torch::Tensor maxpool_cuda(torch::Tensor input, int kernel_size, int stride);
"""

fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_hardswish_mish_cuda', 'fused_conv_subtract_cuda', 'maxpool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool_kernel_size = pool_kernel_size

    def forward(self, x):
        x = fused_ops.fused_conv_subtract_cuda(x, self.conv.weight, self.conv.bias, self.subtract_value, 
                                              self.conv.kernel_size[0], self.conv.stride[0], self.conv.padding[0])
        x = fused_ops.maxpool_cuda(x, self.pool_kernel_size, self.pool_kernel_size)
        x = fused_ops.fused_hardswish