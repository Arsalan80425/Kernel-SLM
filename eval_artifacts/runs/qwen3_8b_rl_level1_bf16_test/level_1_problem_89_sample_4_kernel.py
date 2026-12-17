import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int N, int M, int dim) {
    int batch_idx = blockIdx.x;
    int row_idx = batch_idx * M;
    int col_idx = threadIdx.x;
    int stride = N * M;

    if (batch_idx >= N || col_idx >= M) return;

    float sum = 0.0f;
    for (int i = col_idx; i < M; i += blockDim.x) {
        int input_idx = row_idx + i;
        sum += input[input_idx];
        output[input_idx] = sum;
    }
}

torch::Tensor cumsum_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    int N = input.size(dim);
    int M = input.numel() / N;

    auto output = torch::empty_like(input);
    int block_size = 256;
    dim3 grid(N);
    dim3 block(block_size);

    cumsum_kernel<<<grid, block>>>(input.data_ptr<float>(), output.data_ptr<float>(), N, M, dim);
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
cumsum_extension = load_inline(
    name='cumsum_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['cumsum_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        return cumsum_extension.cumsum_cuda(x, self.dim)