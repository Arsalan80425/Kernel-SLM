import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for argmax with correct output shape
source = """
#include <torch/extension.h>

__global__ void argmax_kernel(const float* input, float* output, int dim, int64_t size, int64_t stride_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_elements = size / stride_dim;
    if (idx >= total_elements) return;

    const int64_t input_idx = idx * stride_dim;
    float max_val = -INFINITY;
    int max_idx = 0;

    for (int i = 0; i < stride_dim; ++i) {
        const int64_t current_idx = input_idx + i * stride_dim;
        const float val = input[current_idx];
        if (val > max_val) {
            max_val = val;
            max_idx = i;
        }
    }

    const int batch_idx = idx / dim2;
    const int dim2_idx = idx % dim2;
    output[batch_idx * dim2 + dim2_idx] = max_idx;
}

torch::Tensor argmax_cuda(torch::Tensor input, int dim) {
    const int64_t size = input.size(dim);
    const int64_t stride_dim = input.stride(dim);
    const int64_t total_elements = input.numel() / size;

    auto output = torch::empty({input.size(0), size}, input.options());
    const int batch_size = input.size(0);
    const int dim2 = size;

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    argmax_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), dim, size, stride_dim);
    return output;
}
"""

cpp_src = """
torch::Tensor argmax_cuda(torch::Tensor input, int dim);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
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
        return fused_ops.argmax_cuda(x, self.dim)