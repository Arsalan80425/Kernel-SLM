import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose3d + MaxPool3d + Sum
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>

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
    v = (lane_id < num_warps) ? shm[lane_id] : -INFINITY;
    v = warp_reduce_max(v);
    return v;
}

__global__ void conv_transpose_max_pool_sum_kernel(
    const float* input, float* output,
    int in_channels, int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int input_depth, int input_height, int input_width,
    int output_depth, int output_height, int output_width
) {
    int batch_idx = blockIdx.x;
    int channel_idx = blockIdx.y;
    int spatial_idx = blockIdx.z;

    if (batch_idx >= output_depth || channel_idx >= output_channels || spatial_idx >= output_height * output_width) return;

    int output_d = batch_idx;
    int output_h = spatial_idx / output_width;
    int output_w = spatial_idx % output_width;

    float max_val = -INFINITY;

    for (int input_d = 0; input_d < input_depth; ++input_d) {
        int start_d = output_d * stride_d - padding_d;
        int end_d = start_d + kernel_d;
        if (start_d < input_depth && end_d > 0) {
            for (int input_h = 0; input_h < input_height; ++input_h) {
                int start_h = output_h * stride_h - padding_h;
                int end_h = start_h + kernel_h;
                if (start_h < input_height && end_h > 0) {
                    for (int input_w = 0; input_w < input_width; ++input_w) {
                        int start_w = output_w * stride_w - padding_w;
                        int end_w = start_w + kernel_w;
                        if (start_w < input_width && end_w > 0) {
                            int input_idx = batch_idx * in_channels * input_depth * input_height * input_width +
                                            channel_idx * input_depth * input_height * input_width +
                                            input_d * input_height * input_width +
                                            input_h * input_width +
                                            input_w;
                            float val = input[input_idx];
                            max_val = fmaxf(max_val, val);
                        }
                    }
                }
            }
        }
    }

    max_val = block_reduce_max(max_val);

    int output_idx = batch_idx * out_channels * output_height * output_width +
                     channel_idx * output_height * output_width +
                     output_h * output_width +
                     output_w;
    output[output_idx] = max_val;
}

torch::Tensor conv_transpose_max_pool_sum_cuda(
    torch::Tensor input, int in_channels, int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w
) {
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_depth = (input_depth + 2 * padding_d - kernel_d) / stride_d + 1;
    int output_height = (input_height + 2 * padding_h - kernel_h) / stride_h + 1;
    int output_width = (input_width + 2 * padding_w - kernel_w) / stride_w + 1;

    auto output = torch::zeros({input.size(0), out_channels, output_depth, output_height, output_width}, input.options());

    dim3 grid(output_depth, out_channels, output_height * output_width);
    dim3 block(256);

    conv_transpose_max_pool_sum_kernel<<<grid, block>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        in_channels, out_channels,
        kernel_d, kernel_h, kernel_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        input_depth, input_height, input_width,
        output_depth, output_height, output_width
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_max_pool_sum_cuda(torch::Tensor input, int in_channels, int out_channels,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_max_pool_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)

    def forward(self, x):
        kernel_size = self.conv_transpose.kernel_size
        stride = self.conv_transpose.stride
        padding = self.conv_transpose.padding
        
        kernel_d = kernel_size[0]
        kernel_h = kernel_size[1]
        kernel_w = kernel_size[2]
        stride_d = stride[0]
        stride_h = stride[1]
        stride_w = stride[2]
        padding_d = padding[0]
        padding_h = padding[1]
        padding_w = padding[2]

        return conv_ext.conv_transpose_max_pool_sum_cuda(
            x, self.conv_transpose.in_channels, self.conv_transpose.out_channels,
            kernel_d, kernel_h, kernel_w,
            stride_d, stride_h, stride_w,
            padding_d, padding_h, padding_w
        )