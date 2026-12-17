```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose3d + BatchNorm3d + Mean subtraction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : 0.0f;
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__global__ void conv_transpose_batchnorm_mean_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var, float eps,
    float* output,
    int input_batch, int input_channels, int input_depth, int input_height, int input_width,
    int output_channels, int output_depth, int output_height, int output_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int pad_d, int pad_h, int pad_w,
    int dilation_d, int dilation_h, int dilation_w,
    int group
) {
    int batch = blockIdx.x;
    int channel = blockIdx.y;

    if (batch >= input_batch || channel >= input_channels) return;

    int input_c = channel % group;
    int output_c = channel / group;

    int input_d_start = pad_d;
    int input_h_start = pad_h;
    int input_w_start = pad_w;

    int output_d_end = input_depth + stride_d - 1;
    int output_h_end = input_height + stride_h - 1;
    int output_w_end = input_width + stride_w - 1;

    float sum = 0.0f;

    for (int k_d = 0; k_d < kernel_d; ++k_d) {
        int input_d = input_d_start + k_d * dilation_d;
        if (input_d >= input_depth) break;

        for (int k_h = 0; k_h < kernel_h; ++k_h) {
            int input_h = input_h_start + k_h * dilation_h;
            if (input_h >= input_height) break;

            for (int k_w = 0; k_w < kernel_w; ++k_w) {
                int input_w = input_w_start + k_w * dilation_w;
                if (input_w >= input_width) break;

                int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                input_c * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;

                sum += input[input_idx];
            }
        }
    }

    float mean = block_reduce_sum(sum) / (kernel_d * kernel_h * kernel_w);

    int output_idx = batch * output_channels * output_depth * output_height * output_width +
                     output_c * output_depth * output_height * output_width +
                     output_d * output_height * output_width +
                     output_h * output_width +
                     output_w;

    output[output_idx] = (input[input_idx] - mean) / sqrtf(running_var[output_c] + eps) * weight[output_c] + bias[output_c];
}

torch::Tensor conv_transpose_batchnorm_mean_cuda(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float eps
) {
    auto input_sizes = input.sizes();
    auto kernel_sizes = weight.sizes();
    auto stride_sizes = input.stride();
    auto padding = {0, 0, 0}; // Assuming default padding

    int input_batch = input_sizes[0];
    int input_channels = input_sizes[1];
    int input_depth = input_sizes[2];
    int input_height = input_sizes[3];
    int input_width = input_sizes[4];

    int output_channels = kernel_sizes[0];
    int kernel_d = kernel_sizes[2];
    int kernel_h = kernel_sizes[3];
    int kernel_w = kernel_sizes[4];

    int output_depth = input_depth + (kernel_d - 1) * stride_sizes[2] - 2 * padding[0] + 1;
    int output_height = input_height + (kernel_h - 1) * stride_sizes[3] - 2 * padding[1] + 1;
    int output_width = input_width + (kernel_w - 1) * stride_sizes[4] - 2 * padding[2] + 1;

    auto output = torch::empty({input_batch, output_channels, output_depth, output_height, output_width}, input.options());

    int block_size = 256;
    int grid_size = input_batch * output_channels;

    conv_transpose_batchnorm_mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        running_mean.const_data_ptr<float>(),
        running_var.const_data_ptr<float>(),
        eps,
        output.mutable_data_ptr<float>(),
        input_batch, input_channels, input_depth, input_height, input_width,
        output_channels, output_depth, output_height, output_width,
        kernel_d, kernel_h, kernel_w,
        stride_sizes[2], stride_sizes[3], stride_sizes[4],
        padding[0], padding[1], padding[2],
        1, 1, 1,
        input_channels / output_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_batchnorm_mean_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float eps);
"""

# Load the CUDA extension
conv_transpose_batchnorm_mean = load_inline(
    name='conv_transpose_batchnorm_mean',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_batchnorm_mean_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __