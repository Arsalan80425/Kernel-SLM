import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float* input, float* output, int N, int D, int S) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * S) return;

    int batch_idx = idx / S;
    int spatial_idx = idx % S;

    float sum = 0.0f;
    for (int i = 0; i < D; ++i) {
        int input_idx = batch_idx * S * D + i * S + spatial_idx;
        sum += input[input_idx];
    }

    output[idx] = sum / D;
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    int N = input.size(dim);
    auto sizes = input.sizes().vec();
    sizes.erase(sizes.begin() + dim);
    auto strides = input.strides().vec();
    strides.erase(strides.begin() + dim);

    torch::Tensor output = torch::empty(sizes, input.options());
    int64_t num_elements = input.numel() / N;

    int block_size = 256;
    int num_blocks = (num_elements + block_size - 1) / block_size;

    mean_kernel<<<num_blocks, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N,
        dim,
        num_elements
    );

    return output;
}
"""

cpp_src = """
torch::Tensor mean_cuda(torch::Tensor input, int dim);
"""

# Compile and load CUDA extension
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