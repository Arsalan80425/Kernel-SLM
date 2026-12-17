import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Optimized CUDA kernel for ELU activation with block size 256 and math.h inclusion
source = """
#include <torch/extension.h>
#include <cmath>

__global__ void elu_kernel(const float* input, float* output, float alpha, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        output[idx] = (x > 0) ? x : alpha * (expf(x) - 1.0f);
    }
}

torch::Tensor elu_cuda(torch::Tensor input, float alpha) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    elu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), alpha, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor elu_cuda(torch::Tensor input, float alpha);
"""

# Compile and load the optimized CUDA extension
elu_extension = load_inline(
    name='elu_extension',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['elu_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return elu_extension.elu_cuda(x, self.alpha)