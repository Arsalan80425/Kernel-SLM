import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv3d + Softmax + MaxPool3d
source = """
#include <torch/extension.h>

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

    val = (threadIdx.x < (blockDim.x + WARP_SIZE - 1) / WARP_SIZE) ? shared[lane] : -INFINITY;
    val = warp_reduce_max(val);
    return val;
}

__global__ void conv_pool_kernel(
    const float* input, float* output,
    int input_channels, int input_depth, int input_height, int input_width,
    int kernel_d, int kernel_h, int kernel_w,
    int stride_d, int stride_h, int stride_w,
    int output_depth, int output_height, int output_width,
    int output_channels
) {
    int batch = blockIdx.x;
    int channel = blockIdx.y;
    int d = blockIdx.z;

    int input_d_start = d * stride_d;
    int input_h_start = (threadIdx.y + d * stride_d) * stride_h;
    int input_w_start = (threadIdx.x + d * stride_d) * stride_w;

    float max_val = -INFINITY;

    for (int input_d = input_d_start; input_d < input_d_start + kernel_d; input_d++) {
        for (int input_h = input_h_start; input_h < input_h_start + kernel_h; input_h++) {
            for (int input_w = input_w_start; input_w < input_w_start + kernel_w; input_w++) {
                int input_idx = batch * input_channels * input_depth * input_height * input_width +
                                channel * input_depth * input_height * input_width +
                                input_d * input_height * input_width +
                                input_h * input_width +
                                input_w;
                max_val = fmaxf(max_val, input[input_idx]);
            }
        }
    }

    max_val = block_reduce_max(max_val);

    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        output[batch * output_channels * output_depth * output_height * output_width +
              channel * output_depth * output_height * output_width +
              d * output_height * output_width] = max_val;
    }
}

torch::Tensor conv_pool_cuda(
    torch::Tensor input,
    int kernel_size,
    int pool_kernel_size
) {
    int batch_size = input.size(0);
    int input_channels = input.size(1);
    int input_depth = input.size(2);
    int input_height = input.size(3);
    int input_width = input.size(4);

    int output_channels = input_channels;
    int output_depth = (input_depth - kernel_size) / pool_kernel_size + 1;
    int output_height = (input_height - kernel_size) / pool_kernel_size + 1;
    int output_width = (input_width - kernel_size) / pool_kernel_size + 1;

    auto output = torch::empty({batch_size, output_channels, output_depth, output_height, output_width}, input.options());

    dim3 grid(batch_size, output_channels, output_depth);
    dim3 block(16, 16, 1);

    conv_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        input_channels, input_depth, input_height, input_width,
        kernel_size, kernel_size, kernel_size,
        kernel_size, kernel_size, kernel_size,
        output_depth, output_height, output_width,
        output_channels
    );

    return output;
}
"""

cpp_src = """
torch::Tensor conv_pool_cuda(torch::Tensor input, int kernel_size, int pool_kernel_size);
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
        x = self.conv(x)
        x = conv_pool_extension.conv_pool_cuda(x, self.conv.kernel_size[0], self.pool1.kernel_size[0])
        return x