import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused subtract and Mish activation
source = """
#include <torch/extension.h>

__global__ void fused_subtract_mish_kernel(const float* input, const float* weights, float* output, 
                                          int num_output_elements, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_output_elements) return;

    float x = input[idx] - weights[0] - weights[1];
    float softplus = logf(1.0f + expf(x));
    output[idx] = x * tanhf(softplus);
}

torch::Tensor fused_subtract_mish_cuda(torch::Tensor input, torch::Tensor weights) {
    TORCH_CHECK(weights.dim() == 1, "Weights must be 1D");
    TORCH_CHECK(weights.numel() == 2, "Weights must have exactly 2 elements");
    
    auto output = torch::empty_like(input);
    int num_output_elements = input.numel();
    
    const int block_size = 256;
    int grid_size = (num_output_elements + block_size - 1) / block_size;
    
    fused_subtract_mish_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weights.data_ptr<float>(),
        output.data_ptr<float>(),
        num_output_elements,
        input.size(0),
        input.size(1),
        input.size(2),
        input.size(3)
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_subtract_mish_cuda(torch::Tensor input, torch::Tensor weights);
"""

# Load the CUDA extension
fused_ops = load_inline(
    name='fused_ops',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_subtract_mish_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2

    def forward(self, x):
        # Extract weights for subtraction
        weights = torch.tensor([self.subtract_value_1, self.subtract_value_2], device=x.device, dtype=x.dtype)
        return fused_ops.fused_subtract_mish_cuda(self.conv(x), weights)