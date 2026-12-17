import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for max reduction along dimension 1
source = """
#include <torch/extension.h>

__global__ void max_reduce_kernel(const float* input, float* output, int batch_size, int dim1, int dim2) {
    int batch_idx = blockIdx.x;
    if (batch_idx >= batch_size) return;

    float max_val = -INFINITY;
    for (int i = threadIdx.x; i < dim1; i += blockDim.x) {
        int input_idx = batch_idx * dim1 * dim2 + i * dim2;
        float current_val = -INFINITY;
        for (int j = 0; j < dim2; ++j) {
            current_val = fmaxf(current_val, input[input_idx + j]);
        }
        max_val = fmaxf(max_val, current_val);
    }
    output[batch_idx] = max_val;
}

torch::Tensor max_reduce_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dimension 1 is supported");
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);
    auto output = torch::empty({batch_size}, input.options());
    const int block_size = 256;
    max_reduce_kernel<<<batch_size, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), batch_size, dim1, dim2
    );
    return output;
}
"""

cpp_src = """
torch::Tensor max_reduce_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
max_reduce = load_inline(
    name='max_reduce',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['max_reduce_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return max_reduce.max_reduce_cuda(x, self.dim)