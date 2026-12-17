import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int64_t dim_size, int64_t stride_dim, int64_t stride_rest) {
    const int64_t batch_idx = blockIdx.x;
    const int64_t row_start = batch_idx * stride_dim;
    
    const int tid = threadIdx.x;
    const int num_elements = dim_size;
    
    // Load elements into shared memory
    __shared__ float shm[256];
    const int max_elements = 256;
    const int elements = tid < num_elements ? 1 : 0;
    
    // First pass: compute prefix sums
    float val = 0.0f;
    if (tid < num_elements) {
        val = input[row_start + tid * stride_rest];
    }
    shm[tid] = val;
    __syncthreads();
    
    for (int s = 1; s < max_elements; s *= 2) {
        if (tid >= s) {
            val += shm[tid - s];
        } else {
            val = shm[tid];
        }
        __syncthreads();
        shm[tid] = val;
    }
    
    // Second pass: write results
    if (tid < num_elements) {
        output[row_start + tid * stride_rest] = shm[tid];
    }
}

torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim) {
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Invalid dimension");
    const int64_t dim_size = input.size(dim);
    const int64_t stride_dim = input.stride(dim);
    const int64_t stride_rest = input.stride((dim + 1) % input.dim());
    
    auto output = torch::empty_like(input);
    const int block_size = 256;
    const int grid_size = input.size(dim);
    
    cumsum_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size,
        stride_dim,
        stride_rest
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim);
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