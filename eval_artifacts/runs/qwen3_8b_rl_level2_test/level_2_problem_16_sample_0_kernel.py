import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused Mish + Add + Hardtanh + Scale
source = """
#include <torch/extension.h>

__global__ void mish_add_hardtanh_scale_kernel(const float* input, float add_value, float scale, float* output, int num_elements) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        
        // Mish activation
        float softplus_x = log1pf(expf(x));
        float mish = x * tanhf(softplus_x);
        
        // Add value and scale
        float scaled = (mish + add_value) * scale;
        
        // Hardtanh activation [-1, 1]
        output[idx] = fminf(fmaxf(scaled, -1.0f), 1.0f);
    }
}

torch::Tensor mish_add_hardtanh_scale_cuda(torch::Tensor input, float add_value, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        add_value,
        scale,
        output.data_ptr<float>(),
        num_elements
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor mish_add_hardtanh_scale_cuda(torch::Tensor input, float add_value, float scale);
"""

# Load the CUDA extension
mish_ops = load_inline(
    name='mish_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['mish_add_hardtanh_scale_cuda'],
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
        return mish_ops.mish_add_hardtanh_scale_cuda(x, self.add_value, self.scale)