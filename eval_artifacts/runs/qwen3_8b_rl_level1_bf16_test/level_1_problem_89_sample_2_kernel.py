import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int N, int dim) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= dim) return;

    if (tid >= N) return;

    output[row * N + tid] = input[row * N + tid];
    if (tid > 0) output[row * N + tid] += output[row * N + tid - 1];
}

torch::Tensor cumsum_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "cumsum_cuda only supports dim=1");
    auto sizes = input.sizes();
    int N = sizes[1];
    auto output = torch::empty_like(input);
    int num_rows = sizes[0];
    
    dim3 grid(num_rows);
    dim3 block(256);
    
    cumsum_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
cumsum_ext = load_inline(
    name='cumsum_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumsum_ext.cumsum_cuda(x, self.dim)