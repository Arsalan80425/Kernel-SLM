import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for Frobenius norm normalization
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void frobenius_norm_kernel(const float* input, float* output, int num_elements) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int stride = blockDim.x;
    
    // Compute sum of squares for this thread's elements
    float sum = 0.0f;
    for (int i = tid; i < num_elements; i += stride) {
        float val = input[i];
        sum += val * val;
    }
    
    // Write to shared memory and perform block reduction
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        sdata[0] = sqrtf(sdata[0]);
    }
    __syncthreads();
    
    // Normalize all elements
    for (int i = tid; i < num_elements; i += stride) {
        output[i] = input[i] / sdata[0];
    }
}

torch::Tensor frobenius_norm_cuda(torch::Tensor input) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    dim3 grid((num_elements + block_size - 1) / block_size);
    frobenius_norm_kernel<<<grid, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), num_elements
    );
    return output;
}
"""

cpp_src = """
torch::Tensor frobenius_norm_cuda(torch::Tensor input);
"""

# Load the CUDA extension
frobenius_norm = load_inline(
    name='frobenius_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['frobenius_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return frobenius_norm.frobenius_norm_cuda(x)