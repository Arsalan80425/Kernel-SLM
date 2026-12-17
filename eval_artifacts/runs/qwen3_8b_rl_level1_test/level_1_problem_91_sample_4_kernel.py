import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the CUDA kernel for fused reverse cumulative sum
source = """
#include <torch/extension.h>

__global__ void reverse_cumsum_kernel(const float* input, float* output, int dim_size) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= dim_size) return;

    int segment_start = tid * blockDim.x * blockDim.y;
    int segment_end = segment_start + blockDim.x * blockDim.y;

    float* shared = sharedMemory<float>();

    for (int i = segment_start; i < segment_end; ++i) {
        shared[i] = input[i];
    }

    __syncthreads();

    for (int i = segment_start; i < segment_end; ++i) {
        int idx = i - segment_start;
        if (idx > 0) {
            shared[i] += shared[i - 1];
        }
    }

    __syncthreads();

    for (int i = segment_start; i < segment_end; ++i) {
        output[i] = shared[i];
    }
}

torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim) {
    int64_t dim_size = input.size(dim);
    int64_t block_size = 256;
    int num_blocks = (dim_size + block_size - 1) / block_size;

    auto output = torch::empty_like(input);
    reverse_cumsum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size
    );
    return output;
}
"""

cpp_src = """
torch::Tensor reverse_cumsum_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
reverse_cumsum = load_inline(
    name='reverse_cumsum',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['reverse_cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return reverse_cumsum.reverse_cumsum_cuda(x, self.dim)