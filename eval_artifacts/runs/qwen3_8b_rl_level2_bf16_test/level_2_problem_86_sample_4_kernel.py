import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused division and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void gelu_div_kernel(const float* input, float divisor, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx] / divisor;
        float cdf = 0.5f * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        output[idx] = val * cdf;
    }
}

torch::Tensor gelu_div_cuda(torch::Tensor input, float divisor) {
    auto output = torch::empty_like(input);
    int64_t size = input.numel();
    const int block_size = 256;
    int num_blocks = (size + block_size - 1) / block_size;
    gelu_div_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), divisor, output.data_ptr<float>(), size);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_div_cuda(torch::Tensor input, float divisor);
"""

# Compile and load the CUDA extension
gelu_div = load_inline(
    name='gelu_div',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['gelu_div_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        x = self.linear(x)
        x = gelu_div.gelu_div_cuda(x, self.divisor)
        return x