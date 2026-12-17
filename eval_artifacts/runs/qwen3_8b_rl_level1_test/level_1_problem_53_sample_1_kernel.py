import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for min reduction
source = """
#include <torch/extension.h>

__global__ void min_reduction_kernel(const float* input, float* output, int N, int S, int M) {
    extern __shared__ float shm[];
    int block_idx = blockIdx.x;
    int tid = threadIdx.x;

    // Compute the linear index for the element in the reduced dimension
    int idx = block_idx * S + tid;

    // Initialize with infinity
    float val = INFINITY;

    // Load element if within bounds
    if (idx < N * M) {
        val = input[idx];
    }

    // Warp-level reduction for min
    for (int offset = 16; offset > 0; offset /= 2) {
        val = fminf(val, shm[tid + offset]);
    }
    shm[tid] = val;
    __syncthreads();

    // Block-level reduction
    if (tid == 0) {
        for (int offset = 16; offset > 0; offset /= 2) {
            val = fminf(val, shm[tid + offset]);
        }
        shm[0] = val;
    }
    __syncthreads();

    // Write result if this is the first block
    if (block_idx == 0 && tid == 0) {
        output[0] = shm[0];
    }
}

torch::Tensor min_reduction_cuda(torch::Tensor input, int dim) {
    // Get input sizes and strides
    auto sizes = input.sizes();
    auto strides = input.strides();
    int64_t N, S, M;

    // Determine the reduced dimension and other dimensions
    switch (dim) {
        case 1:
            N = sizes[0];
            S = sizes[1];
            M = sizes[2];
            break;
        case 2:
            N = sizes[0];
            S = sizes[1];
            M = sizes[2];
            break;
        default:
            throw std::invalid_argument("Unsupported dimension for min reduction");
    }

    // Create output tensor
    torch::Tensor output = torch::empty({N, M}, input.options());

    // Calculate grid and block dimensions
    int num_blocks = S;
    int threads_per_block = 256;
    size_t shared_mem_size = threads_per_block * sizeof(float);

    // Launch kernel
    min_reduction_kernel<<<num_blocks, threads_per_block, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        S,
        M
    );

    return output;
}
"""

cpp_src = """
torch::Tensor min_reduction_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
min_reduction = load_inline(
    name='min_reduction',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['min_reduction_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return min_reduction.min_reduction_cuda(x, self.dim)