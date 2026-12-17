import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for argmin
source = """
#include <torch/extension.h>

__global__ void argmin_kernel(const float *input, int *output, int dim, int dim1, int dim2, int batch_size) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= batch_size * dim1 * dim2) return;

    int b = index / (dim1 * dim2);
    int remainder = index % (dim1 * dim2);
    int i = remainder / dim2;
    int j = remainder % dim2;

    float min_val = FLT_MAX;
    int min_index = -1;

    for (int k = 0; k < dim2; ++k) {
        int idx = b * dim1 * dim2 + i * dim2 + k;
        float val = input[idx];
        if (val < min_val) {
            min_val = val;
            min_index = k;
        }
    }

    output[b * dim1 + i] = min_index;
}

torch::Tensor argmin_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 supported");
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);

    auto output = torch::empty({batch_size, dim1}, input.options().dtype(torch::kInt64));
    int total_elements = batch_size * dim1 * dim2;
    int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;

    argmin_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<int64_t>(),
        dim,
        dim1,
        dim2,
        batch_size
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmin_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmin_cuda = load_inline(
    name='argmin_cuda',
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
        return argmin_cuda.argmin_cuda(x, self.dim)