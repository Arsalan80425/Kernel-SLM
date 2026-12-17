import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Tanh activation
source = """
#include <torch/extension.h>

__global__ void tanh_kernel(const float* input, float* output, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = tanhf(input[idx]);
    }
}

torch::Tensor tanh_cuda(torch::Tensor input) {
    torch::Tensor output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    tanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor tanh_cuda(torch::Tensor input);
"""

# Load the CUDA extension
tanh_extension = load_inline(
    name='tanh_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['tanh_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self):
        super(ModelNew, self).__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tanh_extension.tanh_cuda(x)