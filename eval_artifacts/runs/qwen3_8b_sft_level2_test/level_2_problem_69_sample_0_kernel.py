import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Conv2d + HardSwish + ReLU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_max(float val) {
    for (int mask = 16; mask > 0; mask >>= 1) {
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
    val = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    return warp_reduce_max(val);
}

__global__ void conv_hardswish_relu_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int idx = blockIdx.x;
    if (idx >= batch_size * out_channels) return;

    int b = idx / out_channels;
    int c_out = idx % out_channels;

    int h_out = (input_height + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int w_out = (input_width + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    int c_in = weight[c_out * in_channels];
    float sum = 0.0f;

    for (int h = 0; h < h_out; h++) {
        int h_start = h * stride - padding;
        for (int w = 0; w < w_out; w++) {
            int w_start = w * stride - padding;
            float max_val = -INFINITY;
            for (int i = 0; i < kernel_size; i++) {
                int h_in = h_start + i * dilation;
                for (int j = 0; j < kernel_size; j++) {
                    int w_in = w_start + j * dilation;
                    if (h_in >= 0 && h_in < input_height && w_in >= 0 && w_in < input_width) {
                        int input_idx = b * in_channels * input_height * input_width + c_in * input_height * input_width + h_in * input_width + w_in;
                        float val = input[input_idx];
                        max_val = fmaxf(max_val, val);
                    }
                }
            }
            max_val = block_reduce_max(max_val);
            float x = (val + 3.0f) * val * val / 6.0f;
            x = fmaxf(0.0f, fminf(x, 6.0f));
            sum += x;
        }
    }

    int output_idx = b * out_channels * h_out * w_out + c_out * h_out * w_out;
    output[output_idx] = sum;
}

torch::Tensor conv_hardswish_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    auto input_sizes = input.sizes();
    auto weight_sizes = weight.sizes();
    auto bias_sizes = bias.sizes();

    int batch_size = input_sizes[0];
    int in_channels = input_sizes[1];
    int input_height = input_sizes[2];
    int input_width = input_sizes[3];

    int out_channels = weight_sizes[0];
    int kernel_h = kernel_size;
    int kernel_w = kernel_size;

    int h_out = (input_height + 2 * padding - dilation * (kernel_h - 1) - 1) / stride + 1;
    int w_out = (input_width + 2 * padding - dilation * (kernel_w - 1) - 1) / stride + 1;

    auto output = torch::empty({batch_size, out_channels, h_out, w_out}, input.options());

    int num_blocks = batch_size * out_channels;
    int threads_per_block = 256;

    conv_hardswish_relu_kernel<<<num_blocks, threads_per_block>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        bias.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_height,
        input_width,
        kernel_size,
        stride,
        padding,
        dilation
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_hardswish_relu_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int stride,
    int padding,
    int dilation
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_hardswish_relu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)

    def forward(self, x):
        kernel_size = self.conv.kernel_size[0]
        stride = self.conv.stride[0]
        padding = self.conv.padding[0]
        dilation = self.conv.dilation[0]
        return fused_ops.conv_hardswish_relu_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            kernel_size,
            stride,
            padding,
            dilation
        )