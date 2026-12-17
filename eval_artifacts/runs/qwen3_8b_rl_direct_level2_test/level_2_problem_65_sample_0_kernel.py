import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernels for fused operations
source = """
#include <torch/extension.h>

__global__ void fused_conv_avg_pool_sigmoid_sum_kernel(
    const float* input, float* output,
    int batch_size, int in_channels, int height, int width,
    int out_channels, int kernel_size, int pool_kernel_size,
    int input_stride_n, int input_stride_c, int input_stride_h, int input_stride_w,
    int output_stride_n, int output_stride_c) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch_size) return;

    int n = idx;
    int total_elements = in_channels * height * width;
    int c = idx % total_elements;
    int remaining = c / height;
    int h = remaining % width;
    int w = remaining / width;

    float sum = 0.0f;

    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = h + i;
            int input_w = w + j;
            if (input_h >= 0 && input_h < height && input_w >= 0 && input_w < width) {
                int input_idx = n * input_stride_n + c * input_stride_c + input_h * input_stride_h + input_w * input_stride_w;
                float val = input[input_idx];
                val = val * val;
                sum += val;
            }
        }
    }

    sum /= (kernel_size * kernel_size);
    sum = 1.0f / (1.0f + expf(-sum));
    sum /= (kernel_size * kernel_size);

    int output_idx = n * output_stride_n + c * output_stride_c;
    output[output_idx] = sum;
}

torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(
    torch::Tensor input,
    int kernel_size,
    int pool_kernel_size) {

    int batch_size = input.size(0);
    int in_channels = input.size(1);
    int height = input.size(2);
    int width = input.size(3);

    auto output = torch::empty({batch_size, in_channels}, input.options());

    int total_elements = batch_size * in_channels;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    fused_conv_avg_pool_sigmoid_sum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size, in_channels, height, width,
        in_channels, kernel_size, pool_kernel_size,
        input.stride(0), input.stride(1), input.stride(2), input.stride(3),
        output.stride(0), output.stride(1)
    );

    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_avg_pool_sigmoid_sum_cuda(torch::Tensor input, int kernel_size, int pool_kernel_size);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_avg_pool_sigmoid_sum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.avg_pool = nn.AvgPool2d(pool_kernel_size)

    def forward(self, x):
        return fused_ops.fused_conv_avg_pool_sigmoid_sum_cuda(x, self.conv.kernel_size[0], self.avg_pool.kernel_size[0])