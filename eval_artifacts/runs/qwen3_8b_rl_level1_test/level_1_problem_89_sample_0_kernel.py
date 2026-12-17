import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int dim_size, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    int64_t elements_before_dim = total_elements / dim_size;
    int64_t element_in_dim = idx % dim_size;
    int64_t elements_after_dim = total_elements / dim_size;

    int64_t start_idx = idx - element_in_dim;
    int64_t end_idx = start_idx + dim_size;

    float sum = 0.0f;
    for (int64_t i = start_idx; i < end_idx; ++i) {
        sum += input[i * elements_after_dim];
    }

    output[idx] = sum;
}

torch::Tensor cumsum_cuda(torch::Tensor input, int dim) {
    TORCH_CHECK(input.dim() > dim, "Invalid dimension for cumsum");
    int64_t dim_size = input.size(dim);
    int64_t total_elements = input.numel();

    auto output = torch::empty_like(input);
    int block_size = 256;
    int num_blocks = (total_elements + block_size - 1) / block_size;

    cumsum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim_size, total_elements);

    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int dim);
"""

# Compile and load the CUDA extension
fused_cumsum_cuda = load_inline(
    name='fused_cumsum_cuda',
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
        return fused_cumsum_cuda.cumsum_cuda(x, self.dim)