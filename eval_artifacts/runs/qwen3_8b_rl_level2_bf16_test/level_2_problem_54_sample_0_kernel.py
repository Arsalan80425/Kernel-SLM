import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernels for LeakyReLU and GELU
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

__global__ void leaky_relu_gelu_kernel(const float* input, const float* multiplier, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx] * multiplier[idx];
        float neg_x = -x;
        float neg_x_relu = fmaxf(neg_x, 0.0f);
        float relu = fmaxf(x, 0.0f);
        float gelu = 0.5f * (relu + 0.7978845608f * (neg_x_relu * (1.0f + tanhf(0.7978845608f * (neg_x + 0.044715f * neg_x * neg_x * neg_x)))));
        output[idx] = gelu;
    }
}

torch::Tensor leaky_relu_gelu_cuda(torch::Tensor input, torch::Tensor multiplier) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    leaky_relu_gelu_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), multiplier.data_ptr<float>(), output.data_ptr<float>(), num_elements);
    return output;
}
"""

cpp_src = """
torch::Tensor leaky_relu_gelu_cuda(torch::Tensor input, torch::Tensor multiplier);
"""

# Load the CUDA extension
leaky_gelu = load_inline(
    name='leaky_gelu',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['leaky_relu_gelu_cuda'],
    verbose=True,
)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))

    def forward(self, x):
        x = self.conv(x)
        x = leaky_gelu.leaky_relu_gelu_cuda(x, self.multiplier)
        return x