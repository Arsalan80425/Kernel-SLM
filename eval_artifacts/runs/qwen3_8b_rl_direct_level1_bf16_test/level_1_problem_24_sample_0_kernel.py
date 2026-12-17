import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused LogSoftmax
source = """
#include <torch/extension.h>

__global__ void log_softmax_kernel(const float* input, float* output, int N, int D) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    if (idx >= N * D) return;

    int n = idx / D;
    int d = idx % D;

    sdata[tid] = input[idx];
    __syncthreads();

    // Find max
    float max_val = -INFINITY;
    for (int i = tid; i < D; i += blockDim.x) {
        max_val = fmaxf(max_val, sdata[i * D + n]);
    }
    __syncthreads();

    // Compute sum of exps
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        sum += expf(sdata[i * D + n] - max_val);
    }
    __syncthreads();

    // Compute log(sum)
    float log_sum = logf(sum);
    __syncthreads();

    // Compute final result
    output[idx] = sdata[tid * D + n] - max_val - log_sum;
}

torch::Tensor log_softmax_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int D = input.numel() / N;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = (N * D + block_size - 1) / block_size;

    log_softmax_kernel<<<grid_size, block_size, D * sizeof(float)>>>(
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