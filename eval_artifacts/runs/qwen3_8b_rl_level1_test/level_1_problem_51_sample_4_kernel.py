import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, float* output, int dim, int64_t size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    int64_t total_elements = input->numel();
    int64_t dim_size = input->size(dim);
    int64_t stride = input->stride(dim);

    int64_t start = idx * dim_size;
    int64_t end = start + dim_size;

    float max_val = -INFINITY;
    int64_t max_idx = 0;

    for (int64_t i = start; i < end; ++i) {
        float val = input[i];
        if (val > max_val) {
            max_val = val;
            max_idx = i - start;
        }
    }

    output[idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(dim >= 0 && dim < input.dim(), "Dimension out of range");

    int64_t size = input.size(dim);
    int64_t output_size = input.numel() / size;

    torch::Tensor output = torch::empty({output_size}, input.options().dtype(torch::kInt64));

    int64_t total_elements = output.numel();
    int64_t block_size = 256;
    int64_t grid_size = (total_elements + block_size - 1) / block_size;

    argmax_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<int64_t>(), dim, total_elements);

    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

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