import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for L1 normalization
source = """
#include <torch/extension.h>

__global__ void l1_normalization_kernel(const float* input, float* output, int M, int D) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= M) return;

    int tid = threadIdx.x;
    int stride = blockDim.x;

    float sum = 0.0f;
    for (int i = tid; i < D; i += stride) {
        sum += fabsf(input[row * D + i]);
    }

    smem[tid] = sum;
    __syncthreads();

    for (int s = blockDim.x/2; s > 0; s >>= 1) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        smem[0] /= D;
        output[row * D] = smem[0];
    }
}

torch::Tensor l1_normalization_cuda(torch::Tensor input) {
    int M = input.size(0);
    int D = input.size(1);
    torch::Tensor output = torch::empty(M, input.options());

    int block_size = 256;
    size_t shared_mem = block_size * sizeof(float);

    l1_normalization_kernel<<<M, block_size, shared_mem>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        M,
        D
    );

    return output;
}
"""

cpp_src = """
torch::Tensor l1_normalization_cuda(torch::Tensor input);
"""

# Load the CUDA extension
l1_normalization = load_inline(
    name='l1_normalization',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l1_normalization_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l1_normalization.l1_normalization_cuda(x)