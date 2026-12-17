import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float* input, float* output, int N, int D, int S) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= N) return;

    float sum = 0.0f;
    int stride = blockDim.x;
    int tid = threadIdx.x;

    for (int i = tid; i < D * S; i += stride) {
        sum += input[batch_idx * D * S + i];
    }

    __shared__ float shared_sum[256];
    int lane = threadIdx.x % 32;
    int wid = threadIdx.x / 32;

    shared_sum[lane] = (wid == lane) ? sum : 0.0f;
    __syncthreads();

    sum = (wid == 0) ? (shared_sum[lane] * 32.0f) : 0.0f;
    __syncthreads();

    if (wid == 0) {
        sum = (lane == 0) ? sum / 32.0f : 0.0f;
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[batch_idx] = sum / (D * S);
    }
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    int D = input.size(dim);
    int N = input.numel() / D;
    int S = 1;
    for (int i = 0; i < dim; ++i) S *= input.size(i);
    for (int i = dim + 1; i < input.dim(); ++i) S *= input.size(i);

    torch::Tensor output = torch::empty(N, input.options());
    int block_size = 256;
    mean_kernel<<<N, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D, S);
    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
mean_ext = load_inline(
    name='mean_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mean_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mean_ext.mean_cuda(x, self.dim)