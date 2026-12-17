import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_norm_kernel(const float* input, float* output, int dim) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float sdata[];
    float* shared = sdata;

    // Each thread loads a portion of the row
    float val = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        val += fabsf(input[row * dim + i]);
    }

    // Warp reduction to sum across threads
    for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    // Write to shared memory
    shared[threadIdx.x] = val;
    __syncthreads();

    // Block reduction
    if (threadIdx.x == 0) {
        val = 0.0f;
        for (int offset = blockDim.x/2; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        val = __shfl_down_sync(0xffffffff, val, 0);
        shared[0] = val;
    }
    __syncthreads();

    // Write result to output
    if (threadIdx.x == 0) {
        output[row] = 1.0f / shared[0];
    }
}

torch::Tensor l1_norm_cuda(torch::Tensor input, int dim) {
    auto output = torch::empty({input.size(0)}, input.options());
    const int batch_size = input.size(0);
    const int dim_size = input.size(dim);
    const int block_size = 256;
    const size_t shared_mem = sizeof(float) * block_size;

    l1_norm_kernel<<<batch_size, block_size, shared_mem>>>(
        input.contiguous().data_ptr<float>(),
        output.data_ptr<float>(),
        dim_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor l1_norm_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
l1_norm_cuda = load_inline(
    name='l1_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_norm_cuda.l1_norm_cuda(x, 1)