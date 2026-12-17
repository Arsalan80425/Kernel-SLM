import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused 3D convolution, softmax, and max pooling
source = """
#include <torch/extension.h>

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

__global__ void fused_conv_pool_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    int input_channels,
    int output_channels,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width,
    int batch_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * output_channels * output_depth * output_height * output_width;
    if (idx >= total_elements) return;

    int b = idx / (output_channels * output_depth * output_height * output_width);
    int remaining = idx % (output_channels * output_depth * output_height * output_width);
    int c_out = remaining / (output_depth * output_height * output_width);
    remaining %= (output_depth * output_height * output_width);
    int d_out = remaining / (output_height * output_width);
    remaining %= (output_height * output_width);
    int h_out = remaining / output_width;
    int w_out = remaining % output_width;

    float max_val = -INFINITY;
    for (int c_in = 0; c_in < input_channels; ++c_in) {
        int base_idx = (b * input_channels + c_in) * input_depth * input_height * input_width;
        for (int kd = 0; kd < kernel_depth; ++kd) {
            int d_in_start = d_out * kernel_depth + kd;
            if (d_in_start >= input_depth) break;
            for (int kh = 0; kh < kernel_height; ++kh) {
                int h_in_start = h_out * kernel_height + kh;
                if (h_in_start >= input_height) break;
                for (int kw = 0; kw < kernel_width; ++kw) {
                    int w_in_start = w_out * kernel_width + kw;
                    if (w_in_start >= input_width) break;

                    int input_idx = base_idx + d_in_start * input_height * input_width + h_in_start * input_width + w_in_start;
                    float val = input[input_idx] * weight[c_in * output_channels + c_out] + bias[c_out];
                    max_val = fmaxf(max_val, val);
                }
            }
        }
    }
    max_val = block_reduce_max(max_val);

    int output_idx = b * output_channels * output_depth * output_height * output_width + 
                   c_out * output_depth * output_height * output_width + 
                   d_out * output_height * output_width + 
                   h_out * output_width + 
                   w_out;
    output[output_idx] = max_val;
}

torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int input_channels,
    int output_channels,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width,
    int batch_size
) {
    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());
    int num_blocks = (output.numel() + 255) / 256;
    fused_conv_pool_kernel<<<num_blocks, 256>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        input_channels,
        output_channels,
        kernel_depth,
        kernel_height,
        kernel_width,
        input_depth,
        input_height,
        input_width,
        output_depth,
        output_height,
        output_width,
        batch_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int input_channels,
    int output_channels,
    int kernel_depth,
    int kernel_height,
    int kernel_width,
    int input_depth,
    int input_height,
    int input_width,
    int output_depth,
    int output_height,
    int output_width,
    int batch_size
);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        kernel_depth, kernel_height, kernel_width = self.conv.kernel_size
        input_depth, input_height, input_width = x.shape[2:]
        output_depth = input_depth // kernel_depth
        output_height = input_height // kernel_height
        output_width = input_width // kernel_width
        return fused_ops.fused_conv_pool_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_depth,
            kernel_height,
            kernel_width,
            input_depth,
            input_height,
            input_width,
            output_depth,
            output_height,
            output_width,
            x.size(0)
        )