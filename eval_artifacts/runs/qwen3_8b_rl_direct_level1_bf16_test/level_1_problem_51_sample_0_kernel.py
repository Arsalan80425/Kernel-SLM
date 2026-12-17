import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused argmax
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, float* output, int dim, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int max_val = -INFINITY;
    int max_idx = 0;

    for (int i = 0; i < dim; ++i) {
        int input_idx = idx * dim + i;
        float val = input[input_idx];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    output[idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    int size = input.size(dim);
    torch::Tensor output = torch::empty(size, input.options().dtype(torch::kInt64));
    int total_elements = input.numel() / input.size(dim);

    const int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    argmax_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<int64_t>(), dim, size);

    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
argmax_extension = load_inline(
    name='argmax_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['argmax_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return argmax_extension.argmax_cuda(x, self.dim)