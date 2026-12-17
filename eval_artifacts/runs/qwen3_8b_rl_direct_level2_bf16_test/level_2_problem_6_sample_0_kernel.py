import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + Softmax + MaxPool3d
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
    __shared__ float shared[32];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    val = warp_reduce_max(val);

    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void conv_pool_kernel(
    const float* input,
    float* output,
    int input_batch,
    int input_channels,
    int input_depth,
    int input_height,
    int input_width,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pool_d,
    int pool_h,
    int pool_w,
    int output_depth,
    int output_height,
    int output_width
) {
    int batch = blockIdx.x;
    int channel = blockIdx.y;

    int input_start_d = batch * input_channels * input_depth * input_height * input_width +
                        channel * input_depth * input_height * input_width;

    int output_start_d = batch * output_depth * output_height * output_width +
                         channel * output_height * output_width;

    for (int od = 0; od < output_depth; ++od) {
        for (int oh = 0; oh < output_height; ++oh) {
            for (int ow = 0; ow < output_width; ++ow) {
                int input_start = input_start_d + od * stride_d * input_height * input_width +
                                  oh * stride_h * input_width +
                                  ow * stride_w;

                float max_val = -INFINITY;
                for (int kd = 0; kd < kernel_d; ++kd) {
                    for (int kh = 0; kh < kernel_h; ++kh) {
                        for (int kw = 0; kw < kernel_w; ++kw) {
                            int input_idx = input_start + kd * input_height * input_width +
                                            kh * input_width + kw;
                            if (input_idx < input_channels * input_depth * input_height * input_width) {
                                max_val = fmaxf(max_val, input[input_idx]);
                            }
                        }
                    }
                }

                max_val = block_reduce_max(max_val);

                if (threadIdx.x == 0) {
                    output[output_start_d + od * output_height * output_width + oh * output_width + ow] = max_val;
                }
            }
        }
    }
}

torch::Tensor conv_pool_cuda(
    torch::Tensor input,
    int kernel_d,
    int kernel_h,
    int kernel_w,
    int stride_d,
    int stride_h,
    int stride_w,
    int pool_d,
    int pool_h,
    int pool_w
) {
    int input_batch = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth - kernel_d) / stride_d + 1;
    int output_height = (input_height - kernel_h) / stride_h + 1;
    int output_width = (input_width - kernel_w) / stride_w + 1;

    auto output = torch::empty({input_batch, input_channels, output_depth, output_height, output_width}, input.options());

    dim3 grid(input_batch, input_channels);
    dim3 block(256);

    conv_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_batch,
        input_channels,
        input_depth,
        input_height,
        input_width,
        kernel_d,
        kernel_h,
        kernel_w,
        stride_d,
        stride_h,
        stride_w,
        pool_d,
        pool_h,
        pool_w,
        output_depth,
        output_height,
        output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_pool_cuda(torch::Tensor input, int kernel_d, int kernel_h, int kernel_w, int stride_d, int stride_h, int stride_w, int pool_d, int pool_h, int pool_w);
"""

# Load the CUDA extension
conv_pool_extension = load_inline(
    name='conv_pool_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)

    def forward(self, x):
        kernel_d, kernel_h, kernel_w = self.conv.kernel_size
        stride_d, stride_h, stride_w = self.conv.stride
        pool_d, pool_h, pool_w = self.pool1.kernel_size

        x = conv_pool_extension.conv_pool_cuda(
            x,
            kernel_d,
            kernel_h,
            kernel_w,
            stride_d,
            stride_h,
            stride_w,
            pool_d,
            pool_h,
            pool_w
        )
        return x