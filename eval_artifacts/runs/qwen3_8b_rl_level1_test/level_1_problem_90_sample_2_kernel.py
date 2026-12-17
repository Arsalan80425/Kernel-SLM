import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cumulative product along a dimension
source = """
#include <torch/extension.h>

__global__ void cumprod_kernel(const float* input, float* output, int N, int M) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= N) return;

    float prod = 1.0f;
    for (int i = 0; i < M; ++i) {
        int input_idx = row * M + i;
        prod *= input[input_idx];
        output[input_idx] = prod;
    }
}

torch::Tensor cumprod_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    auto sizes = input.sizes().vec();
    int N = sizes[0], M = sizes[1];
    auto output = torch::empty_like(input);
    cumprod_kernel<<<N, 256>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, M);
    return output;
}
"""

cpp_src = """
torch::Tensor cumprod_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
cumprod_cuda = load_inline(
    name='cumprod_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumprod_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumprod_cuda.cumprod_cuda(x, self.dim)