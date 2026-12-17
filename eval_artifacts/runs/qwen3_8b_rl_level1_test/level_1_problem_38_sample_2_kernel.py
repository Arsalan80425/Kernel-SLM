import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_norm_kernel(const float* input, float* output, int dim) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int num_elements = dim;

    extern __shared__ float sdata[];

    float val = 0.0f;
    for (int i = tid; i < num_elements; i += blockDim.x) {
        val += fabsf(input[row * dim + i]);
    }
    sdata[tid] = val;
    __syncthreads();

    // Block-wide sum reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        sdata[0] = (sdata[0] == 0.0f) ? 1.0f : sdata[0];
    }
    __syncthreads();

    const float reciprocal = 1.0f / sdata[0];
    const float scale = reciprocal * dim;

    for (int i = tid; i < num_elements; i += blockDim.x) {
        output[row * dim + i] = input[row * dim + i] * scale;
    }
}

torch::Tensor l1_norm_cuda(torch::Tensor input, int dim) {
    const int batch_size = input.size(0);
    const int num_elements = input.size(dim);

    auto output = torch::empty_like(input);

    const int block_size = 256;
    const size_t shared_mem_size = block_size * sizeof(float);

    l1_norm_kernel<<<batch_size, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor l1_norm_cuda(torch::Tensor input, int dim);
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
        return l1_norm_extension.l1_norm_cuda(x, x.size(1))