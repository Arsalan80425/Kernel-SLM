import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for LogSoftmax
source = """
#include <torch/extension.h>

__global__ void log_softmax_kernel(const float* input, float* output, int N, int D) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int n = blockIdx.x;
    int d = tid;

    if (n >= N || d >= D) return;

    smem[tid] = input[n * D + d];
    __syncthreads();

    // Max reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        smem[tid] += fmaxf(smem[tid + s], smem[tid - s]);
        __syncthreads();
    }

    if (tid == 0) {
        smem[0] = fmaxf(smem[0], smem[1]);
    }
    __syncthreads();

    // Max value
    float max_val = smem[0];

    // Sum reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) {
        smem[0] += smem[1];
    }
    __syncthreads();

    // Sum value
    float sum_val = smem[0];

    // Compute log_softmax
    output[n * D + d] = (smem[tid] - max_val) - logf(sum_val);
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int D = input.numel() / N;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = N;

    log_softmax_kernel<<<grid_size, block_size, block_size * sizeof(float)>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N,
        D
    );

    return output;
}
"""

cpp_src = """
torch::Tensor log_softmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
log_softmax_cuda = load_inline(
    name='log_softmax_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['log_softmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return log_softmax_cuda.log_softmax_cuda(x, self.dim)