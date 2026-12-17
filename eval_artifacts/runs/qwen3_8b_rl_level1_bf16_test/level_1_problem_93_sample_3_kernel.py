import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for masked cumulative sum
source = """
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* output, int dim_size, int total_elements) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    
    if (row >= total_elements) return;
    
    float sum = 0.0f;
    for (int i = tid; i < dim_size; i += blockDim.x) {
        if (mask[row * dim_size + i]) {
            sum += x[row * dim_size + i];
        }
    }
    
    __shared__ float shared_sum[256];
    shared_sum[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) shared_sum[tid] += shared_sum[tid + s];
        __syncthreads();
    }
    
    if (tid == 0) {
        output[row] = shared_sum[0];
    }
}

torch::Tensor masked_cumsum_cuda(torch::Tensor x, torch::Tensor mask, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    int total_elements = x.size(0);
    int dim_size = x.size(1);
    
    torch::Tensor output = torch::zeros({total_elements}, x.options());
    
    const int block_size = 256;
    int grid_size = total_elements;
    
    masked_cumsum_kernel<<<grid_size, block_size>>>(
        x.const_data_ptr<float>(),
        mask.const_data_ptr<bool>(),
        output.mutable_data_ptr<float>(),
        dim_size,
        total_elements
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