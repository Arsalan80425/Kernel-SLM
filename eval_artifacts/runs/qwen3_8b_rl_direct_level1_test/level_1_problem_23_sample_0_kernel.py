import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused softmax
source = """
#include <torch/extension.h>

__global__ void softmax_kernel(const float* input, float* output, int batch_size, int dim) {
    extern __shared__ float smem[];
    int batch_idx = blockIdx.x;
    int tid = threadIdx.x;

    if (batch_idx >= batch_size) return;

    int input_offset = batch_idx * dim;
    int output_offset = batch_idx * dim;

    // Load input values into shared memory
    smem[tid] = input[input_offset + tid];
    __syncthreads();

    // Find max value
    float max_val = -INFINITY;
    for (int i = tid; i < dim; i += blockDim.x) {
        max_val = fmaxf(max_val, smem[i]);
    }
    __syncthreads();

    // Compute sum of exps
    float sum = 0.0f;
    for (int i = tid; i < dim; i += blockDim.x) {
        sum += expf(smem[i] - max_val);
    }
    __syncthreads();

    // Compute normalization factor
    float inv_sum = 1.0f / sum;
    __syncthreads();

    // Write output
    for (int i = tid; i < dim; i += blockDim.x) {
        output[output_offset + i] = expf(smem[i] - max_val) * inv_sum;
    }
}

torch::Tensor softmax_cuda(torch::Tensor input) {
    int batch_size = input.size(0);
    int dim = input.size(1);
    auto output = torch::empty_like(input);

    int block_size = 256;
    int grid_size = batch_size;
    size_t shared_mem_size = block_size * sizeof(float);

    softmax_kernel<<<grid_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor softmax_cuda(torch::Tensor input);
"""

# Load the CUDA extension
softmax_extension = load_inline(
    name='softmax_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return softmax_extension.softmax_cuda(x)