import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused Conv1d
source = """
#include <torch/extension.h>

__global__ void fused_conv1d_kernel(const float* input, const float* weight, float* output, 
                                    int N, int C_in, int L_in, int C_out, int L_out, 
                                    int kernel_size, int stride, int dilation, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    // Compute output indices
    int n = idx / (C_out * L_out);
    int remainder = idx % (C_out * L_out);
    int c_out = remainder / L_out;
    int l_out = remainder % L_out;

    // Compute input parameters
    int c_in = (c_out * C_in) / C_out;
    int l_in_start = l_out * stride - (kernel_size - 1) * dilation;
    int l_in_end = l_in_start + kernel_size * dilation;

    // Convolution computation
    float sum = 0.0f;
    for (int i = l_in_start; i < l_in_end; i += dilation) {
        if (i >= L_in) break;
        int w_idx = (c_out * C_in + c_in) * kernel_size + (i - l_in_start) * dilation;
        sum += input[n * C_in * L_in + c_in * L_in + i] * weight[w_idx];
    }
    output[idx] = sum;
}

torch::Tensor fused_conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int kernel_size = weight.size(2);
    int L_out = (L_in - kernel_size * dilation) / stride + 1;
    
    auto output = torch::empty({N, C_out, L_out}, input.options());
    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    fused_conv1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        weight.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, L_in, C_out, L_out,
        kernel_size, stride, dilation, 1
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor fused_conv1d_cuda(torch::Tensor input, torch::Tensor weight, int stride, int dilation);
"""

# Load the CUDA extension
fused_conv = load_inline(
    name='fused_conv',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['fused_conv1d_cuda'],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, dilation=dilation, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_conv.fused_conv1d_cuda(
            x, 
            self.conv1d.weight, 
            self.conv1d.stride[0], 
            self.conv1d.dilation[0]
        )