import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_normalize_kernel(const float* input, float* output, int dim, int batch_size) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int elements_per_thread = (dim + 255) / 256;
    int start = tid * elements_per_thread;
    float sum = 0.0f;

    // Compute squared sum of row elements
    for (int i = start; i < dim; i += 256) {
        int idx = row * dim + i;
        sum += input[idx] * input[idx];
    }

    // Block-wide reduction for sum
    __shared__ float shared[256];
    shared[tid] = sum;
    __syncthreads();

    for (int s = 16; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        float norm = sqrtf(shared[0]);
        for (int i = start; i < dim; i += 256) {
            int idx = row * dim + i;
            output[idx] = input[idx] / norm;
        }
    }
}

torch::Tensor l2_normalize_cuda(torch::Tensor input) {
    int dim = input.size(1);
    int batch_size = input.size(0);
    torch::Tensor output = torch::empty_like(input);
    
    dim3 grid(batch_size);
    dim3 block(256);
    l2_normalize_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, batch_size);
    
    return output;
}
"""

cpp_src = """
torch::Tensor l2_normalize_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l2_normalize = load_inline(
    name='l2_normalize',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_normalize_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2_normalize.l2_normalize_cuda(x)