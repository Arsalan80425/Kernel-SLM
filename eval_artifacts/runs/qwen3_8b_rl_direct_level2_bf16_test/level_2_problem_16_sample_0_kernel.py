import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Define CUDA kernel for fused operations
source = """
#include <torch/extension.h>

__global__ void mish_hardtanh_add_scale_kernel(
    const float* input, float* output,
    int num_elements,
    float add_value, float scale
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        // Mish activation
        float softplus = logf(1.0f + expf(x));
        float mish = x * tanhf(softplus);
        // Add value
        mish += add_value;
        // Hardtanh
        mish = fminf(fmaxf(mish, -1.0f), 1.0f);
        // Scale
        output[idx] = mish * scale;
    }
}

torch::Tensor mish_hardtanh_add_scale_cuda(torch::Tensor input, float add_value, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    mish_hardtanh_add_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        num_elements,
        add_value,
        scale
    );
    return output;
}
"""

cpp_src = """
torch::Tensor mish_hardtanh_add_scale_cuda(torch::Tensor input, float add_value, float scale);
"""

# Load the CUDA extension
mish_ops = load_inline(
    name='mish_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_hardtanh_add_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super().__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        x = self.conv_transpose(x)
        return mish_ops.mish_hardtanh_add_scale_cuda(x, self.add_value, self.scale)