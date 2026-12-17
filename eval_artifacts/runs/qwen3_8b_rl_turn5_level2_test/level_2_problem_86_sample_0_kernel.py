import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused division and GELU
source = """
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/extension.h>

__global__ void fused_div_gelu_kernel(const float* input, float divisor, float* output, int output_size) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= output_size) return;

    int idx = row * output_size;
    for (int i = 0; i < output_size; ++i) {
        float val = input[idx + i] / divisor;
        float gelu = 0.5f * val * (1.0f + tanhf(0.7978845608f * (val + 0.044715f * val * val * val)));
        output[idx + i] = gelu;
    }
}

torch::Tensor fused_div_gelu_cuda(torch::Tensor input, float divisor) {
    auto output = torch::empty_like(input);
    int output_size = input.size(1);
    int num_rows = input.size(0);
    const int block_size = 256;
    int grid_size = (num_rows + block_size - 1) / block_size;
    fused_div_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), divisor, output.data_ptr<float>(), output_size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_div_gelu_cuda(torch::Tensor input, float divisor);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_div_gelu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor):
        super().__init__()
        self.linear = nn.Linear(input_size, output_size)
        self.divisor = divisor

    def forward(self, x):
        x = self.linear(x)
        x = fused_ops.fused_div_gelu_cuda(x, self.divisor)
        return x