import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(
    const float* input,
    float* output,
    int N,
    int C,
    int H_in,
    int W_in,
    int H_out,
    int W_out,
    int kernel_size,
    int stride,
    int padding
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H_out * W_out;
    if (index >= total_elements) return;

    // Calculate output indices
    int n = index / (C * H_out * W_out);
    int remainder = index % (C * H_out * W_out);
    int c = remainder / (H_out * W_out);
    remainder = remainder % (H_out * W_out);
    int i = remainder / W_out;
    int j = remainder % W_out;

    // Calculate input window start
    int h_start = i * stride - padding;
    int w_start = j * stride - padding;

    // Check if window is within bounds
    if (h_start < 0 || h_start + kernel_size > H_in || w_start < 0 || w_start + kernel_size > W_in) {
        output[index] = 0.0f;
        return;
    }

    // Compute average
    float sum = 0.0f;
    for (int kh = 0; kh < kernel_size; ++kh) {
        int h = h_start + kh;
        for (int kw = 0; kw < kernel_size; ++kw) {
            int w = w_start + kw;
            if (h >= 0 && h < H_in && w >= 0 && w < W_in) {
                sum += input[n * C * H_in * W_in + c * H_in * W_in + h * W_in + w];
            }
        }
    }
    output[index] = sum / (kernel_size * kernel_size);
}

torch::Tensor avg_pool2d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding
) {
    TORCH_CHECK(input.dim() == 4, "Input must be 4D (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());
    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool2d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out,
        kernel_size, stride, padding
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
        stride = self.avg_pool.stride if self.avg_pool.stride != 1 else kernel_size
        padding = self.avg_pool.padding
        return avg_pool_cuda.avg_pool2d_cuda(x, kernel_size, stride, padding)