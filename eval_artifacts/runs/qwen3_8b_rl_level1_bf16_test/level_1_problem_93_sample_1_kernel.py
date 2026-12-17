import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, int N) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int row_idx = blockIdx.x;

    // Load elements into shared memory
    smem[tid] = (mask[tid + blockIdx.x * blockDim.x] ? x[tid + blockIdx.x * blockDim.x] : 0.0f);
    __syncthreads();

    // Compute prefix sum
    for (int i = tid; i < N; i += blockDim.x) {
        smem[i] = (i == 0) ? smem[i] : smem[i] + smem[i - 1];
    }
    __syncthreads();

    // Write results
    for (int i = tid; i < N; i += blockDim.x) {
        output[row_idx * N + i] = smem[i];
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    int N = x.size(1);
    auto output = torch::empty_like(x);
    
    int block_size = 256;
    int grid_size = x.size(0);
    size_t shared_mem_size = block_size * sizeof(float);
    
    masked_cumsum_kernel<<<grid_size, block_size, shared_mem_size>>>(
        x.contiguous().data_ptr<float>(),
        mask.contiguous().data_ptr<bool>(),
        output.data_ptr<float>(),
        N
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim);
"""

# Load the CUDA extension
masked_cumsum = load_inline(
    name='masked_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['masked_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, mask):
        return masked_cumsum.masked_cumsum_cuda(x, mask, self.dim)