import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_norm_kernel(const float* input, float* output, int batch_size, int dim_size) {
    extern __shared__ float shared_sum[];
    int row = blockIdx.x;
    if (row >= batch_size) return;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim_size; i += blockDim.x) {
        sum += fabsf(input[row * dim_size + i]);
    }
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    // Block reduction for sum
    for (int stride = blockDim.x/2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        shared_sum[0] /= dim_size;
    }
    __syncthreads();

    // Apply normalization
    for (int i = threadIdx.x; i < dim_size; i += blockDim.x) {
        output[row * dim_size + i] = input[row * dim_size + i] / shared_sum[0];
    }
}

torch::Tensor l1_norm_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim_size = input.size(1);
    auto output = torch::empty_like(input);
    
    const int block_size = 256;
    dim3 grid(batch_size);
    dim3 block(block_size);
    size_t shared_mem = block_size * sizeof(float);
    
    l1_norm_kernel<<<grid, block, shared_mem>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim_size
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor l1_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_norm_extension = load_inline(
    name='l1_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_norm_extension.l1_norm_cuda(x)