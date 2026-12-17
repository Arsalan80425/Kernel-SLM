import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Mish + Hardtanh + Add + Scale
source = """
#include <torch/extension.h>

__global__ void fused_mish_hardtanh_add_scale_kernel(const float* input, const float add_value, const float scale, float* output, int num_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float x = input[idx];
        // Mish activation
        float softplus = logf(1.0f + expf(x));
        float mish = x * tanhf(softplus);
        // Add value
        mish += add_value;
        // Hardtanh
        float clamped = fminf(fmaxf(mish, -1.0f), 1.0f);
        // Scale
        output[idx] = clamped * scale;
    }
}

torch::Tensor fused_mish_hardtanh_add_scale_cuda(torch::Tensor input, float add_value, float scale) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_mish_hardtanh_add_scale_kernel<<<grid_size, block_size>>>(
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
torch::Tensor fused_mish_hardtanh_add_scale_cuda(torch::Tensor input, float add_value, float scale);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_mish_hardtanh_add_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale

    def forward(self, x):
        x = self.conv_transpose(x)
        x = fused_ops.fused_mish_hardtanh_add_scale_cuda(x, self.add_value, self.scale)
        return x