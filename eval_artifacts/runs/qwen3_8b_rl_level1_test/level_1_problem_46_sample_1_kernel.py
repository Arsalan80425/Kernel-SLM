import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for 3D average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(const float* input, float* output, 
                                 int N, int C, int D, int H, int W,
                                 int kernel_size, int stride, int padding,
                                 int D_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C * D_out * H_out * W_out) return;

    // Calculate output indices
    int n = idx / (C * D_out * H_out * W_out);
    int remainder = idx % (C * D_out * H_out * W_out);
    int c = remainder / (D_out * H_out * W_out);
    remainder %= (D_out * H_out * W_out);
    int d_out = remainder / (H_out * W_out);
    remainder %= (H_out * W_out);
    int h_out = remainder / W_out;
    int w_out = remainder % W_out;

    // Calculate input window start indices
    int d_start = d_out * stride - padding;
    int h_start = h_out * stride - padding;
    int w_start = w_out * stride - padding;

    // Check window boundaries
    int valid_elements = 0;
    float sum = 0.0f;

    for (int dd = 0; dd < kernel_size; ++dd) {
        int d = d_start + dd;
        if (d < 0 || d >= D) continue;
        for (int dh = 0; dh < kernel_size; ++dh) {
            int h = h_start + dh;
            if (h < 0 || h >= H) continue;
            for (int dw = 0; dw < kernel_size; ++dw) {
                int w = w_start + dw;
                if (w < 0 || w >= W) continue;
                sum += input[((n * C + c) * D + d) * H * W + h * W + w];
                valid_elements++;
            }
        }
    }

    output[idx] = valid_elements > 0 ? sum / valid_elements : 0.0f;
}

torch::Tensor avg_pool3d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);
    
    int D_out = (D + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W + 2 * padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    
    int total_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    avg_pool3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        kernel_size, stride, padding,
        D_out, H_out, W_out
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
        kernel_size = self.avg_pool.kernel_size
        stride = self.avg_pool.stride if self.avg_pool.stride != 1 else kernel_size
        padding = self.avg_pool.padding
        return avg_pool3d.avg_pool3d_cuda(x, kernel_size, stride, padding)