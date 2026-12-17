import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused argmin reduction
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float* input, int* output, int N, int D, int dim) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int block_offset = blockIdx.x * D;
    
    // Each thread processes a chunk of elements
    float min_val = INFINITY;
    int min_idx = -1;
    
    for(int i = tid; i < D; i += blockDim.x) {
        int idx = block_offset + i;
        float val = input[idx];
        if(val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }
    
    // Block-wide reduction
    for(int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if(tid < stride) {
            if(min_idx != -1 && smem[tid + stride] != INFINITY) {
                if(min_val > smem[tid + stride]) {
                    min_val = smem[tid + stride];
                    min_idx = smem[tid + stride + blockDim.x];
                }
            }
        }
        tid >>= 1;
    }
    
    if(tid == 0) {
        smem[0] = min_val;
        smem[blockDim.x] = min_idx;
    }
    __syncthreads();
    
    if(min_idx != -1) {
        if(tid == 0) {
            output[blockIdx.x] = min_idx;
        }
    }
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() > dim, "dim out of range");
    int N = input.size(dim);
    int D = 1;
    for(int i = 0; i < input.dim(); ++i) {
        if(i != dim) D *= input.size(i);
    }
    
    auto output = torch::empty({N}, input.options());
    int block_size = 256;
    size_t shared_mem = (block_size * 2) * sizeof(float);
    
    argmin_kernel<<<N, block_size, shared_mem>>>(
        input.data_ptr<float>(),
        output.data_ptr<int>(),
        N, D, dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_ext = load_inline(
    name='argmin_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_ext.argmin_cuda(x, self.dim)