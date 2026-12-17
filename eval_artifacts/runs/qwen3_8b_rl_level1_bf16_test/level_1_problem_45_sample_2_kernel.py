import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused average pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void avg_pool_kernel(const float* input, float* output, 
                                int N, int C, int H, int W,
                                int kernel_size, int stride, int padding,
                                int H_out, int W_out) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= N * C * H_out * W_out) return;

    // Compute batch, channel, output_h, output_w
    int n = index / (C * H_out * W_out);
    int remainder = index % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int output_h = remainder / W_out;
    int output_w = remainder % W_out;

    // Calculate input window coordinates
    int input_h_start = output_h * stride - padding;
    int input_w_start = output_w * stride - padding;

    // Compute sum of window elements
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int input_h = input_h_start + i;
            int input_w = input_w_start + j;
            if (input_h >= 0 && input_h < H && input_w >= 0 && input_w < W) {
                int input_idx = n * C * H * W + c * H * W + input_h * W + input_w;
                sum += input[input_idx];
            }
        }
    }

    // Write result
    int output_idx = n * C * H_out * W_out + c * H_out * W_out + output_h * W_out + output_w;
    output[output_idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    // Calculate output dimensions
    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    // Launch kernel
    int total_windows = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_windows + block_size - 1) / block_size;
    
    avg_pool_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool_cuda = load_inline(
    name='avg_pool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size[0]
        stride = self.avg_pool.stride[0] if isinstance(self.avg_pool.stride, tuple) else self.avg_pool.stride
        padding = self.avg_pool.padding[0] if isinstance(self.avg_pool.padding, tuple) else self.avg_pool.padding
        return avg_pool_cuda.avg_pool_cuda(x, kernel_size, stride, padding)