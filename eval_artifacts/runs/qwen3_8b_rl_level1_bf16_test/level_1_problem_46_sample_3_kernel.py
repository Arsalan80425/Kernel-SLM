import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                  int N, int C, int D, int H, int W,
                                  int kernel_size, int stride, int padding,
                                  int output_D, int output_H, int output_W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * output_D * output_H * output_W) return;

    // Calculate output indices
    int n = idx / (C * output_D * output_H * output_W);
    int remainder = idx % (C * output_D * output_H * output_W);
    int c = remainder / (output_D * output_H * output_W);
    remainder %= (output_D * output_H * output_W);
    int d_out = remainder / (output_H * output_W);
    remainder %= (output_H * output_W);
    int h_out = remainder / output_W;
    int w_out = remainder % output_W;

    // Calculate input window bounds
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Sum the window elements
    float sum = 0.0f;
    for (int kd = 0; kd < kernel_size; ++kd) {
        int d = d_start + kd;
        if (d < 0 || d >= D) continue;
        
        for (int kh = 0; kh < kernel_size; ++kh) {
            int h = h_start + kh;
            if (h < 0 || h >= H) continue;
            
            for (int kw = 0; kw < kernel_size; ++kw) {
                int w = w_start + kw;
                if (w < 0 || w >= W) continue;
                
                sum += input[n * C * D * H * W + c * D * H * W + d * H * W + h * W + w];
            }
        }
    }

    output[idx] = sum / (kernel_size * kernel_size * kernel_size);
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    int output_D = (D + 2 * padding - kernel_size) / stride + 1;
    int output_H = (H + 2 * padding - kernel_size) / stride + 1;
    int output_W = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, output_D, output_H, output_W}, input.options());
    
    int num_elements = N * C * output_D * output_H * output_W;
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding,
        output_D, output_H, output_W
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool3d = load_inline(
    name='avg_pool3d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool3d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool3d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool3d.avg_pool3d_cuda(x, self.avg_pool.kernel_size[0], self.avg_pool.stride[0], self.avg_pool.padding[0])