import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, scaling, and min reduction
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cublasLt.h>
#include <c10/cuda/CUDADeviceUtils.h>

#define WARP_SIZE 32

// Fused Conv + Scale + Min Reduction kernel
__global__ void fused_conv_scale_min_kernel(
    const float* input,
    const float* weight,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    float scale_factor) {

    const int n = blockIdx.x / (height * width);
    const int hw = blockIdx.x % (height * width);
    const int h = hw / width;
    const int w = hw % width;

    const int c_out = blockIdx.y;
    const int threads_per_block = 256;
    const int num_warps = threads_per_block / WARP_SIZE;

    // Load weight and bias
    float* weight_ptr = (float*)malloc(out_channels * in_channels * kernel_h * kernel_w * sizeof(float));
    cudaMemcpy(weight_ptr, weight, out_channels * in_channels * kernel_h * kernel_w * sizeof(float), cudaMemcpyDeviceToDevice);

    // Compute sum for this (n, h, w, c_out)
    float sum = 0.0f;
    for (int c_in = 0; c_in < in_channels; ++c_in) {
        int idx = (n * in_channels + c_in) * height * width + h * width + w;
        float val = input[idx];
        val *= scale_factor;
        sum += val;
    }

    // Block-wide reduction for min
    for (int mask = num_warps - 1; mask > 0; mask >>= 1) {
        sum = fminf(sum, __shfl_xor_sync(0xffffffff, sum, mask, WARP_SIZE));
    }

    // Write final result
    if (threadIdx.x == 0) {
        int idx = (n * out_channels + c_out) * height * width + h * width + w;
        output[idx] = sum;
    }
}

torch::Tensor fused_conv_scale_min_cuda(torch::Tensor input, torch::Tensor weight, float scale_factor) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D");
    TORCH_CHECK(weight.dim() == 4, "Weight must be 4D");
    
    const int batch_size = input.size(0);
    const int in_channels = input.size(1);
    const int height = input.size(2);
    const int width = input.size(3);
    const int out_channels = weight.size(0);
    const int kernel_h = weight.size(2);
    const int kernel_w = weight.size(3);

    auto output = torch::empty({batch_size, out_channels, height, width}, input.options());
    
    const dim3 grid(batch_size * height * width, out_channels);
    const dim3 block(256);
    
    fused_conv_scale_min_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        height,
        width,
        kernel_h,
        kernel_w,
        1,
        1,
        scale_factor
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_scale_min_cuda(torch::Tensor input, torch::Tensor weight, float scale_factor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_scale_min_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor

    def forward(self, x):
        return fused_ops.fused_conv_scale_min_cuda(x, self.conv.weight, self.scale_factor)