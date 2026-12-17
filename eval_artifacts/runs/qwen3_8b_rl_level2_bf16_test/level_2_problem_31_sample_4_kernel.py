import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused convolution + min + bias + scaling
source = """
#include <torch/extension.h>

__global__ void fused_conv_min_bias_scale_kernel(
    const float* input,
    const float* bias,
    float constant_value,
    float scaling_factor,
    float* output,
    int num_output_elements,
    int bias_stride
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_output_elements) {
        const float val = input[idx];
        const float min_val = fminf(val, constant_value);
        const float biased = min_val + bias[idx / bias_stride];
        output[idx] = biased * scaling_factor;
    }
}

torch::Tensor fused_conv_min_bias_scale_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float constant_value,
    float scaling_factor
) {
    const int num_output_elements = input.numel();
    const int bias_stride = bias.stride(0);
    const int block_size = 256;
    const int grid_size = (num_output_elements + block_size - 1) / block_size;
    
    auto output = torch::empty_like(input);
    fused_conv_min_bias_scale_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        bias.const_data_ptr<float>(),
        constant_value,
        scaling_factor,
        output.mutable_data_ptr<float>(),
        num_output_elements,
        bias_stride
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv_min_bias_scale_cuda(
    torch::Tensor input,
    torch::Tensor bias,
    float constant_value,
    float scaling_factor
);
"""

# Compile and load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv_min_bias_scale_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor

    def forward(self, x):
        return fused_ops.fused_conv_min_bias_scale_cuda(
            x,
            self.bias,
            self.constant_value,
            self.scaling_factor
        )