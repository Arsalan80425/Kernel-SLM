import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused argmax kernel
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, int* output, int batch_size, int dim1, int dim2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int b = idx / dim2;
    int d2 = idx % dim2;

    if (b >= batch_size || d2 >= dim2) return;

    float max_val = -INFINITY;
    int max_idx = 0;

    for (int i = 0; i < dim1; ++i) {
        int input_idx = b * dim1 * dim2 + i * dim2 + d2;
        float val = input[input_idx];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    output[idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(dim == 1, "Only dim=1 is supported for this kernel");
    int batch_size = input.size(0);
    int dim1 = input.size(1);
    int dim2 = input.size(2);
    int total_threads = batch_size * dim2;

    auto output = torch::empty({batch_size, dim2}, input.options().dtype(torch::kInt64));

    int block_size = 256;
    int grid_size = (total_threads + block_size - 1) / block_size;

    argmax_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<int64_t>(),
        batch_size,
        dim1,
        dim2
    );

    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
argmax_ext = load_inline(
    name='argmax_ext',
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
        return argmax_ext.argmax_cuda(x, self.dim)