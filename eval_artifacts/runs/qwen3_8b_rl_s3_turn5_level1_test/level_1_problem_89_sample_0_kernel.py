import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused cumulative sum
source = """
#include <torch/extension.h>

__global__ void cumsum_kernel(const float* input, float* output, int64_t size, int64_t stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx];
        if (idx > 0) {
            output[idx] += output[idx - stride];
        }
    }
}

torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    int64_t stride = input.stride(dim);
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    cumsum_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, stride);
    return output;
}
"""

cpp_src = """
torch::Tensor cumsum_cuda(torch::Tensor input, int64_t dim);
"""

# Load the CUDA extension
cumsum_extension = load_inline(
    name='cumsum_extension',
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
        return cumsum_extension.cumsum_cuda(x, self.dim)