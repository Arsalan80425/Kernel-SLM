import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define the fused GELU and division CUDA kernel
source = """
#include <torch/extension.h>

__global__ void gelu_div_kernel(const float* input, float* output, float divisor, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        float gelu = 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
        output[idx] = gelu / divisor;
    }
}

torch::Tensor gelu_div_cuda(torch::Tensor input, float divisor) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    gelu_div_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), divisor, num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor gelu_div_cuda(torch::Tensor input, float divisor);
"""

# Load the CUDA extension
gelu_div_extension = load_inline(
    name='gelu_div_extension',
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
        x = gelu_div_extension.gelu_div_cuda(x, self.divisor)
        return x