import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for fused L2 normalization
source = """
#include <torch/extension.h>

__global__ void l2_norm_kernel(const float* input, float* output, int rows, int cols) {
    extern __shared__ float shared[];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    if (row >= rows) return;

    float sum_sq = 0.0f;
    for (int i = tid; i < cols; i += blockDim.x) {
        sum_sq += input[row * cols + i] * input[row * cols + i];
    }

    __shared__ float s_sum_sq[256];
    s_sum_sq[tid] = sum_sq;
    __syncthreads();

    for (int s = blockDim.x/2; s>0; s>>=1) {
        if (tid < s) {
            s_sum_sq[tid] += s_sum_sq[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared[0] = sqrtf(s_sum_sq[0]);
    }
    __syncthreads();

    for (int i = tid; i < cols; i += blockDim.x) {
        output[row * cols + i] = input[row * cols + i] / shared[0];
    }
}

torch::Tensor l2_norm_cuda(torch::Tensor input) {
    int rows = input.size(0);
    int cols = input.size(1);
    auto output = torch::empty_like(input);
    const int block_size = 256;
    l2_norm_kernel<<<rows, block_size, block_size*sizeof(float)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), rows, cols
    );
    return output;
}
"""

cpp_src = """
torch::Tensor l2_norm_cuda(torch::Tensor input);
"""

# Load the optimized CUDA extension
l2_norm_cuda = load_inline(
    name='l2_norm_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['l2_norm_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return l2_norm_cuda.l2_norm_cuda(x)