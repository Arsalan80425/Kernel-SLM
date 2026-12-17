import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused average pooling
source = """
#include <torch/extension.h>

__global__ void avg_pool1d_kernel(const float* input, float* output, 
                                 int N, int C, int L,
                                 int kernel_size, int stride, int padding,
                                 int L_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * C * L_out;
    if (idx >= total) return;

    int n = idx / (C * L_out);
    int remainder = idx % (C * L_out);
    int c = remainder / L_out;
    int l_out = remainder % L_out;

    int l_start = l_out * stride - padding;
    int l_end = l_start + kernel_size;
    l_end = min(l_end, L);

    float sum = 0.0f;
    for (int l = l_start; l < l_end; ++l) {
        sum += input[n * C * L + c * L + l];
    }
    output[idx] = sum / kernel_size;
}

torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding) {
    int N = input.size(0);
    int C = input.size(1);
    int L = input.size(2);
    int L_out = (L + 2*padding - kernel_size) / stride + 1;
    
    auto output = torch::empty({N, C, L_out}, input.options());
    int total = N * C * L_out;
    int block_size = 256;
    int grid_size = (total + block_size - 1) / block_size;
    
    avg_pool1d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, L,
        kernel_size, stride, padding,
        L_out
    );
    return output;
}
"""

cpp_src = """
torch::Tensor avg_pool1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding);
"""

# Load the CUDA extension
avg_pool1d = load_inline(
    name='avg_pool1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['avg_pool1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return avg_pool1d.avg_pool1d_cuda(x, self.avg_pool.kernel_size, self.avg_pool.stride, self.avg_pool.padding)