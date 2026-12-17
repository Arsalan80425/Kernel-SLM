import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 2D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(const float* input, float* output, 
                                  int N, int C, int H, int W, 
                                  int kernel_size, int stride, int padding, 
                                  int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int remainder = idx % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Calculate input window start indices
    int h_start = i * stride - padding;
    int w_start = j * stride - padding;

    // Sum the valid window elements
    float sum = 0.0f;
    for (int dh = 0; dh < kernel_size; ++dh) {
        for (int dw = 0; dw < kernel_size; ++dw) {
            int h_in = h_start + dh;
            int w_in = w_start + dw;
            if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                sum += input[n * C * H * W + c * H * W + h_in * W + w_in];
            }
        }
    }

    // Write output
    output[idx] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);
    
    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    
    int total_elements = N * C * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        kernel_size, stride, padding,
        H_out, W_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool_cuda = load_inline(
    name='avg_pool_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool2d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool2d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        kernel_size = self.avg_pool.kernel_size
        stride = self.avg_pool.stride
        padding = self.avg_pool.padding
        return avg_pool_cuda.avg_pool2d_cuda(x, kernel_size, stride, padding)