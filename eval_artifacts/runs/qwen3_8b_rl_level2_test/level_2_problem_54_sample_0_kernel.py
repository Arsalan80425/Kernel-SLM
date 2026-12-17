import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused activation functions
source = """
#include <torch/extension.h>

__global__ void fused_act_kernel(const float* input, const float* multiplier, float* output, int num_elements, int multiplier_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        const int channel = idx % multiplier_size;
        float val = input[idx] * multiplier[channel];
        float leaky = val > 0 ? val : val * 0.01f;
        float gelu = leaky * 0.5f * (1.0f + tanhf(0.7978845608f * (leaky + 0.044715f * leaky * leaky * leaky)));
        output[idx] = gelu;
    }
}

torch::Tensor fused_act_cuda(torch::Tensor input, torch::Tensor multiplier) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int multiplier_size = multiplier.size(0);
    const int block_size = 256;
    const int grid_size = (num_elements + block_size - 1) / block_size;
    fused_act_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), multiplier.data_ptr<float>(), output.data_ptr<float>(), num_elements, multiplier_size);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_act_cuda(torch::Tensor input, torch::Tensor multiplier);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_act_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU()  # Maintain submodule for state_dict compatibility

    def forward(self, x):
        x = self.conv(x)
        x = fused_ops.fused_act_cuda(x, self.multiplier)
        return x