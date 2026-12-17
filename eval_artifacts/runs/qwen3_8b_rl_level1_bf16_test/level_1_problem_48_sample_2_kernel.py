import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float* input, float* output, int N, int D, int stride_n, int stride_d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * D) return;

    int n = idx / D;
    int d = idx % D;

    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        sum += input[n * stride_n + d * stride_d + i * stride_d];
    }

    output[n * D + d] = sum / D;
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    int D = input.numel() / N;
    torch::Tensor output = torch::empty({N, D}, input.options());
    int stride_n = input.stride(dim);
    int stride_d = input.stride(dim + 1);

    int num_blocks = (N * D + 256) / 256;
    mean_kernel<<<num_blocks, 256>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, D, stride_n, stride_d);
    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
mean_extension = load_inline(
    name='mean_extension',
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
        return mean_extension.mean_cuda(x, self.dim)