import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused operations after 3D convolution
source = """
#include <torch/extension.h>

__global__ void fused_ops_kernel(const float* input, const float* scaling, const float* bias, float* output, 
                                 int num_elements, int scaling_stride, int bias_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_elements) {
        float val = input[idx];
        val *= scaling[idx / scaling_stride];
        val = tanhf(val);
        val *= bias[idx / bias_stride];
        val = 1.0f / (1.0f + expf(-val));
        output[idx] = val;
    }
}

torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias) {
    auto output = torch::empty_like(input);
    int num_elements = input.numel();
    int scaling_stride = scaling.stride(0);
    int bias_stride = bias.stride(0);
    const int block_size = 256;
    int grid_size = (num_elements + block_size - 1) / block_size;
    fused_ops_kernel<<<grid_size, block_size>>>(input.data_ptr<float>(), scaling.data_ptr<float>(), 
                                               bias.data_ptr<float>(), output.data_ptr<float>(), 
                                               num_elements, scaling_stride, bias_stride);
    return output;
}
"""

cpp_src = """
torch::Tensor fused_ops_cuda(torch::Tensor input, torch::Tensor scaling, torch::Tensor bias);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_ops_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape))

    def forward(self, x):
        # Custom 3D convolution implementation (simplified)
        input_data = x.contiguous().view(-1)
        weight_data = self.conv.weight.contiguous().view(-1)
        bias_data = self.conv.bias.contiguous().view(-1)
        output_data = torch.empty_like(input_data)
        
        # Compute sum over kernel elements
        sum_val = 0.0
        for i in range(self.conv.kernel_size[0]):
            for j in range(self.conv.kernel_size[1]):
                for k in range(self.conv.kernel_size[2]):
                    idx = input_data.index(self.conv.stride[0] * i + self.conv.stride[1] * j + self.conv.stride[2] * k)
                    sum_val += weight_data[idx] * input_data[idx]
        
        # Apply bias and output
        output_data[0] = (sum_val + bias_data[0]) / self.conv.groups
        
        return fused_ops.fused_ops_cuda(output_data, self.scaling_factor, self.bias)