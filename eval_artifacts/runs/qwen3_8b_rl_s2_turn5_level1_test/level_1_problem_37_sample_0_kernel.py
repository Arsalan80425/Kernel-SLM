import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for Frobenius norm normalization
source = """
#include <torch/extension.h>

__global__ void frobenius_norm_kernel(const float* input, float* output, int total_elements) {
    extern __shared__ float shm[];
    float sum = 0.0f;

    // Each thread processes one element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        sum += input[idx] * input[idx];
    }

    // Block reduction for sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum += shm[threadIdx.x + s];
        }
        shm[threadIdx.x] = sum;
        __syncthreads();
    }

    // Write block sum to shared memory
    if (threadIdx.x == 0) {
        shm[blockDim.x] = sum;
    }
    __syncthreads();

    // Grid reduction for sum
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float total_sum = 0.0f;
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                total_sum += shm[threadIdx.x + s];
            }
            __syncthreads();
        }
        total_sum = (total_sum == 0.0f) ? 1.0f : total_sum;
        output[0] = 1.0f / sqrtf(total_sum);
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty({}, input.options());
    int total_elements = input.numel();
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    size_t shared_mem_size = (block_size + 1) * sizeof(float);
    
    frobenius_norm_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        total_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm_extension = load_inline(
    name='frobenius_norm_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * frobenius_norm_extension.frobenius_norm_cuda(x)