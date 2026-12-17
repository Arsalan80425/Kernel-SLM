import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for argmin operation
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float* input, float* output, int batch_size, int dim1, int dim2) {
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch_idx >= batch_size) return;

    float min_val = INFINITY;
    int min_idx = -1;

    for (int i = 0; i < dim1; ++i) {
        int idx = batch_idx * dim1 * dim2 + i * dim2;
        float val = input[idx];
        if (val < min_val) {
            min_val = val;
            min_idx = i;
        }
    }

    output[batch_idx] = min_idx;
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);

    auto output = torch::empty({batch_size}, input.options());

    int block_size = 256;
    int grid_size = (batch_size + block_size - 1) / block_size;

    argmin_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        dim1,
        dim2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_extension = load_inline(
    name='argmin_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmin_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmin_extension.argmin_cuda(x, self.dim)