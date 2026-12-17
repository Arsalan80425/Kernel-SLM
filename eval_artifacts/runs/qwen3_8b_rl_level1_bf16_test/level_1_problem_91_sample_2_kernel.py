import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define fused reverse cumulative sum CUDA kernel
source = """
#include <torch/extension.h>

__global__ void fused_reverse_cumsum_kernel(const float* input, float* output, int N, int D, int S) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        int pos = idx * S + i;
        float val = input[pos];
        sum += val;
        output[pos] = sum;
    }
}

torch::Tensor fused_reverse_cumsum_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int D = input.numel() / N;
    int S = input.stride(dim);

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (N + block_size - 1) / block_size;
    
    fused_reverse_cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, D, S
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_reverse_cumsum_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
fused_cumsum = load_inline(
    name='fused_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_reverse_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return fused_cumsum.fused_reverse_cumsum_cuda(x, self.dim)