import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution, element-wise operations, and average pooling
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, float* output, int H_in, int W_in, int H_out, int W_out, 
                                 int kernel_size, float subtract1, float subtract2, int pool_kernel, 
                                 int pool_stride) {
    int tile_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_tiles = H_out * W_out;
    if (tile_idx >= total_tiles) return;

    int tile_h = tile_idx / W_out;
    int tile_w = tile_idx % W_out;
    
    int start_h = tile_h * pool_stride;
    int start_w = tile_w * pool_stride;

    float sum = 0.0f;
    for (int i = 0; i < pool_kernel; ++i) {
        for (int j = 0; j < pool_kernel; ++j) {
            int h = start_h + i;
            int w = start_w + j;
            if (h < H_in && w < W_in) {
                int idx = (h * W_in + w) * H_out * W_out + tile_idx;
                sum += input[idx];
            }
        }
    }
    output[tile_idx] = sum / (pool_kernel * pool_kernel);
}

torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, float subtract1, float subtract2, 
                             int pool_kernel, int pool_stride) {
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = input.size(2) / pool_stride;
    int W_out = input.size(3) / pool_stride;
    
    auto output = torch::empty({H_out, W_out}, input.options());
    int total_tiles = H_out * W_out;
    int block_size = 256;
    int grid_size = (total_tiles + block_size - 1) / block_size;
    
    fused_ops_kernel<<<grid_size, block_size>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        H_in, W_in, H_out, W_out,
        kernel_size, subtract1, subtract2,
        pool_kernel, pool_stride
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, int kernel_size, float subtract1, float subtract2, 
                             int pool_kernel, int pool_stride);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.avgpool = nn.AvgPool2d(kernel_size_pool)

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_ops_cuda(x, self.conv.kernel_size[0], self.subtract1_value, self.subtract2_value,
                                     self.avgpool.kernel_size[0], self.avgpool.stride[0])
        return x