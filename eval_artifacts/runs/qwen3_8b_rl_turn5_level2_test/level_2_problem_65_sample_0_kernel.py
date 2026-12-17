import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Corrected CUDA code with fused operations
source = """
#include <torch/extension.h>
#include <c10/cuda/CUDACachingAllocator.h>

__global__ void fused_conv_pool_sigmoid_sum_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int batch_size,
    int in_channels,
    int out_channels,
    int input_height,
    int input_width,
    int kernel_size,
    int pool_kernel_size
) {
    int bc = blockIdx.x;
    int b = bc / out_channels;
    int c = bc % out_channels;

    int stride = blockDim.x;
    int tid = threadIdx.x;

    float sum = 0.0f;

    // Compute output spatial dimensions after pooling
    int output_height = input_height / pool_kernel_size;
    int output_width = input_width / pool_kernel_size;

    for (int h = tid; h < output_height; h += stride) {
        for (int w = 0; w < output_width; w += stride) {
            int input_h_start = h * pool_kernel_size;
            int input_w_start = w * pool_kernel_size;

            for (int h_offset = 0; h_offset < pool_kernel_size; ++h_offset) {
                for (int w_offset = 0; w_offset < pool_kernel_size; ++w_offset) {
                    int input_h = input_h_start + h_offset;
                    int input_w = input_w_start + w_offset;

                    if (input_h < input_height && input_w < input_width) {
                        int input_idx = b * in_channels * input_height * input_width +
                                        c * input_height * input_width +
                                        input_h * input_width +
                                        input_w;
                        sum += input[input_idx];
                    }
                }
            }
        }
    }

    __shared__ float shared_sum[256];
    shared_sum[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[bc] = shared_sum[0];
    }
}

torch::Tensor fused_conv_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int pool_kernel_size
) {
    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int input_height = input.size(2);
    int input_width = input.size(3);

    int out_channels = weight.size(0);
    int output_height = input_height / pool_kernel_size;
    int output_width = input_width / pool_kernel_size;

    auto output = torch::empty({batch_size, out_channels}, input.options());

    int total_blocks = batch_size * out_channels;
    int block_size = 256;

    fused_conv_pool_sigmoid_sum_kernel<<<total_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_channels,
        out_channels,
        input_height,
        input_width,
        kernel_size,
        pool_kernel_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int kernel_size,
    int pool_kernel_size
);
"""

# Load the corrected CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_pool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_pool_sigmoid_sum_cuda(
            x,
            self.conv.weight,
            self.conv.bias,
            self.conv.kernel_size[0],
            self.avg_pool.kernel_size[0]
        )