import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused mean reduction
source = """
#include <torch/extension.h>

__global__ void mean_kernel(const float *input, float *output, int N, int C, int D, int stride_dim1, int stride_dim2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C;
    if (idx >= total_elements) return;

    int n = idx / C;
    int c = idx % C;

    float sum = 0.0f;
    for (int d = 0; d < D; ++d) {
        int input_idx = n * stride_dim1 + c * stride_dim2 + d;
        sum += input[input_idx];
    }
    output[idx] = sum / D;
}

torch::Tensor mean_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported");
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);

    auto output = torch::empty({N, C}, input.options());
    int total_elements = N * C;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    mean_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C, D,
        input.stride(1), input.stride(2)
    );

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