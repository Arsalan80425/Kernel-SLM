import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Mish + Add + Hardtanh + Scale operations
source = """
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <math.h>

__global__ void mish_add_hardtanh_scale_kernel(
    const float* input, float* output,
    float add_value, float scale,
    int num_elements
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        
        // Mish activation
        float hard_swish = fmaxf(0.0f, fminf(x + 3.0f, 6.0f)) * x / 6.0f;
        float mish = x * tanhf(hard_swish);
        
        // Add value and scale
        float val = (mish + add_value) * scale;
        
        // Hardtanh [-1, 1]
        output[idx] = fmaxf(-1.0f, fminf(val, 1.0f));
    }
}

torch::Tensor mish_add_hardtanh_scale_cuda(
    torch::Tensor input, float add_value, float scale
) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    
    mish_add_hardtanh_scale_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        add_value,
        scale,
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
        self.conv_transpose = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, output_padding=output_padding
        )
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        x = self.conv_transpose(x)
        x = mish_ops.mish_add_hardtanh_scale_cuda(x, self.add_value, self.scale)
        return x