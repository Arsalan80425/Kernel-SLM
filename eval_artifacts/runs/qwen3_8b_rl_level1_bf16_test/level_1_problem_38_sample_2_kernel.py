import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_normalization_kernel(const float* input, float* output, int batch_size, int dim) {
    const int row = blockIdx.x;
    if (row >= batch_size) return;

    const float* row_input = input + row * dim;
    float* row_output = output + row * dim;

    __shared__ float shared_sum[256];
    __shared__ int shared_count[256];

    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    float sum = 0.0f;
    int count = 0;

    // First pass: accumulate sum and count
    for (int i = tid; i < dim; i += stride) {
        sum += fabsf(row_input[i]);
        count++;
    }

    shared_sum[tid] = sum;
    shared_count[tid] = count;
    __syncthreads();

    // Block-wide reduction for sum and count
    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_sum[tid] += shared_sum[tid + s];
            shared_count[tid] += shared_count[tid + s];
        }
        __syncthreads();
    }

    const float mean = shared_sum[0] / shared_count[0];
    if (tid == 0) {
        row_output[0] = mean;
    }

    // Second pass: divide elements by mean
    for (int i = tid; i < dim; i += stride) {
        row_output[i] = row_input[i] / mean;
    }
}

torch::Tensor l1_normalization_cuda(torch::Tensor input) {
    const int batch_size = input.size(0);
    const int dim = input.size(1);
    torch::Tensor output = torch::empty_like(input);
    
    const int block_size = 256;
    l1_normalization_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor l1_normalization_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_norm = load_inline(
    name='l1_norm',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_normalization_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_norm.l1_normalization_cuda(x)