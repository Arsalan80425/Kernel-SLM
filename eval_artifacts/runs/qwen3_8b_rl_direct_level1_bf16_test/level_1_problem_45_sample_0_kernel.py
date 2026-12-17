import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused average pooling CUDA kernel
source = """
#include <torch/extension.h>

__global__ void avg_pool2d_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    int kernel_size, int stride, int padding,
    int H_out, int W_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * H_out * W_out);
    int rem = idx % (C * H_out * W_out);
    int c = rem / (H_out * W_out);
    rem = rem % (H_out * W_out);
    int h_out = rem / W_out;
    int w_out = rem % W_out;

    // Calculate input window start indices
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Check if window is within bounds
    if (h_start < 0 || w_start < 0 || 
        h_start + kernel_size > H || w_start + kernel_size > W) {
        output[idx] = 0.0f;
        return;
    }

    // Compute average of window
    float sum = 0.0f;
    for (int i = 0; i < kernel_size; ++i) {
        for (int j = 0; j < kernel_size; ++j) {
            int h_in = h_start + i;
            int w_in = w_start + j;
            sum += input[n * C * H * W + c * H * W + h_in * W + w_in];
        }
    }
    output[idx] = sum / (kernel_size * kernel_size);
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
    int H = input.size(2);
    int W = input.size(3);

    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    int total_elements = N * C * H_out * W_out;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    avg_pool2d_kernel<<<grid_size, block_size>>>(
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
torch::Tensor avg_pool2d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool2d_ext = load_inline(
    name='avg_pool2d_ext',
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
        return avg_pool2d_ext.avg_pool2d_cuda(x, kernel_size, stride, padding)