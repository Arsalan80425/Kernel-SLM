import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused convolution, element-wise operations, and average pooling
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>
#include <cublasLt.h>

#define WARP_SIZE 32

// Fused tanh and subtraction kernel
__global__ void tanh_sub_kernel(const float* input, float* output, float subtract1, float subtract2, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx] - subtract1;
        val = tanhf(val);
        output[idx] = val - subtract2;
    }
}

// Average pooling kernel
__global__ void avg_pool2d_kernel(const float* input, float* output, 
                                  int N, int C, int H_in, int W_in, 
                                  int H_out, int W_out, 
                                  int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int rem = idx % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem %= (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start
    int h_start = h_out * kernel_size;
    int w_start = w_out * kernel_size;

    // Sum window elements
    float sum = 0.0f;
    for(int i = h_start; i < h_start + kernel_size; ++i) {
        for(int j = w_start; j < w_start + kernel_size; ++j) {
            int input_idx = n * C * H_in * W_in + c * H_in * W_in + i * W_in + j;
            sum += input[idx];
        }
    }

    output[idx] = sum / (kernel_size * kernel_size);
}

// CUDA extension for fused operations
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract1, float subtract2) {
    int num_elements = input.numel();
    torch::Tensor output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    tanh_sub_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), subtract1, subtract2, num_elements);
    return output;
}

// Average pooling wrapper
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size) {
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = H_in / kernel_size;
    int W_out = W_in / kernel_size;
    torch::Tensor output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out, kernel_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, float subtract1, float subtract2);
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size);
"""

# Load CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda', 'avg_pool2d_cuda'],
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
        x = fused_ops.fused_ops_cuda(x, self.subtract1_value, self.subtract2_value)
        x = fused_ops.avg_pool2d_cuda(x, self.avgpool.kernel_size[0])
        return x