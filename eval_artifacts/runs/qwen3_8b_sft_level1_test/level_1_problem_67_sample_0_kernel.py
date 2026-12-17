import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA code for fused Conv1d kernel
source = """
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, float* output, 
                              int in_channels, int out_channels, int kernel_size, 
                              int stride, int padding, int dilation, 
                              int B, int C_in, int L_in, int C_out, int L_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * L_out) return;

    // Compute batch, channel, output position
    int batch = idx / (C_out * L_out);
    int remaining = idx % (C_out * L_out);
    int channel_out = remaining / L_out;
    int l_out = remaining % L_out;

    // Compute input window start position
    int l_in_start = l_out * stride - padding;
    int l_in_end = l_in_start + kernel_size;

    // Apply dilation
    l_in_start = l_in_start / dilation;
    l_in_end = l_in_end / dilation;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C_in; ++c_in) {
        for (int k = 0; k < kernel_size; ++k) {
            int l_in = l_in_start + k * dilation;
            if (l_in >= 0 && l_in < L_in) {
                int input_idx = batch * C_in * L_in + c_in * L_in + l_in;
                int weight_idx = channel_out * C_in * kernel_size + c_in * kernel_size + k;
                sum += input[input_idx] * weight[weight_idx];
            }
        }
    }

    output[idx] = sum;
}

torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation) {
    TORCH_CHECK(input.dim() == 3, "Input must be 3D (batch, channels, length)");
    TORCH_CHECK(weight.dim() == 3, "Weight must be 3D (out_channels, in_channels, kernel_size)");
    
    int B = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    int L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto output = torch::empty({B, C_out, L_out}, input.options());
    
    int total_elements = B * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        C_in, C_out, kernel_size,
        stride, padding, dilation,
        B, C_in, L_in, C_out, L_out
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv1d_cuda = load_inline(
    name='conv1d_cuda',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv1d_cuda.conv1d_cuda(x, self.conv1d.weight, self.conv1d.stride[0], self.conv1d.padding[0], self.conv1d.dilation[0])