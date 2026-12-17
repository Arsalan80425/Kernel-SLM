import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused cumulative sum along a specified dimension
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int batch_size, int N, int dim) {
    int row = blockIdx.x;
    if (row >= batch_size) return;

    int tid = threadIdx.x;
    if (tid >= N) return;

    int input_idx = row * N + tid;
    int output_idx = row * N + tid;

    // Load input value
    float val = input[input_idx];

    // Compute prefix sum
    float sum = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        sum += input[row * N + i];
        output[row * N + i] = sum;
    }
}

torch::Tensor cumsum_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() >= 2, "Input must have at least 2 dimensions");
    TORCH_CHECK(dim >= 1 && dim < input.dim(), "Invalid dim for cumsum");

    int batch_size = input.size(dim);
    int N = input.numel() / batch_size;

    auto output = torch::empty_like(input);
    int block_size = 256;
    int grid_size = batch_size;

    cumsum_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        batch_size,
        N,
        dim
    );

    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
cumsum_ext = load_inline(
    name='cumsum_ext',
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
        return cumsum_ext.cumsum_cuda(x, self.dim)