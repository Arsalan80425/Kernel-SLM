import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for ConvTranspose2d
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define WARP_SIZE 32

__device__ __forceinline__ float warp_reduce_sum(float val) {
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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : 0.0f;
    val = warp_reduce_sum(val);
    return val;
}

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int input_batch,
    int input_channels,
    int input_height,
    int input_width,
    int output_channels,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w,
    bool bias_enabled,
    const float* bias
) {
    int batch = blockIdx.x;
    int output_c = blockIdx.y;
    int output_h = blockIdx.z;

    // Calculate output width
    int output_w = (input_width - 1) * stride_w + kernel_w - 2 * padding_w;
    if (output_w < 0) output_w = 1;

    // Calculate input window dimensions
    int input_h_start = output_h * stride_h - padding_h;
    int input_h_end = input_h_start + kernel_h;
    int input_w_start = (output_w - 1) * stride_w + kernel_w - 2 * padding_w;
    int input_w_end = input_w_start + kernel_w;

    // Check if window is valid
    if (input_h_start < 0 || input_h_end > input_height || input_w_start < 0 || input_w_end > input_width) {
        return;
    }

    // Calculate input window positions
    int input_h_start_clamped = max(input_h_start, 0);
    int input_h_end_clamped = min(input_h_end, input_height);
    int input_w_start_clamped = max(input_w_start, 0);
    int input_w_end_clamped = min(input_w_end, input_width);

    // Calculate output position in input
    int input_h_offset = output_h * stride_h - padding_h;
    int input_w_offset = (output_w - 1) * stride_w + kernel_w - 2 * padding_w;

    // Calculate sum of input * weight
    float sum = 0.0f;
    for (int i = input_h_start_clamped; i < input_h_end_clamped; ++i) {
        int input_h_idx = i * stride_h + padding_h;
        for (int j = input_w_start_clamped; j < input_w_end_clamped; ++j) {
            int input_w_idx = j * stride_w + padding_w;
            if (input_h_idx >= input_height || input_w_idx >= input_width) continue;
            int input_idx = batch * input_channels * input_height * input_width +
                            input_c * input_height * input_width +
                            input_h_idx * input_width +
                            input_w_idx;
            int weight_idx = output_c * input_channels * kernel_h * kernel_w +
                             input_c * kernel_h * kernel_w +
                             (i - input_h_start_clamped) * kernel_w +
                             (j - input_w_start_clamped);
            sum += input[input_idx] * weight[weight_idx];
        }
    }

    // Apply bias if enabled
    if (bias_enabled) sum += bias[output_c];

    // Write output
    output[output_c * input_batch * output_height * output_w + batch * output_height * output_w + output_h * output_w + output_w] = sum;
}

torch::Tensor conv_transpose2d_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int padding_h,
    int padding_w,
    int dilation_h,
    int dilation_w
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int output_channels = weight.size(0);
    int output_height = (input_height - 1) * stride_h + kernel_h - 2 * padding_h;
    int output_width = (input_width - 1) * stride_w + kernel_w - 2 * padding_w;

    auto output = torch::empty({input_batch, output_channels, output_height, output_width}, input.options());

    dim3 grid(input_batch, output_channels, output_height);
    dim3 block(256);

    conv_transpose2d_kernel<<<grid, block>>>(
        input.contiguous().data_ptr<float>(),
        weight.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_height,
        input_width,
        output_channels,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        padding_h,
        padding_w,
        dilation_h,
        dilation_w,
        bias.defined(),
        bias.defined() ? bias.contiguous().data_ptr<float>() : nullptr
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose2d_cuda(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int kernel_h, int kernel_w, int stride_h, int stride_w, int padding_h, int padding_w, int dilation_h, int dilation_w);
"""

# Load the CUDA extension
conv_transpose_cuda = load_inline(
    name='conv_transpose_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = (1, 1)
        self.bias = bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_h, kernel_w = self.kernel_size
        stride_h, stride_w = self.stride
        padding_h, padding_w = self.padding
        dilation_h, dilation_w = self.dilation
        return conv_transpose_cuda.conv_transpose2d_cuda(
            x,
            self.weight,
            self.bias if self.bias else torch.empty(0),
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            padding_h,
            padding_w,
            dilation_h,
            dilation_w
        )