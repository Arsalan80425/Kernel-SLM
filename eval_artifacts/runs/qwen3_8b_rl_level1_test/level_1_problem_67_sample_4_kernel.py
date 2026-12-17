import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Custom CUDA kernel for fused ConvTranspose + Pooling
source = """
#include <torch/extension.h>

__global__ void conv_transpose_pool_kernel(
    const float* input,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int L_out,
    int kernel_size, int stride, int padding,
    int output_padding, float pool_ratio
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * C_out * L_out) return;

    // Decompose index into N, C_out, L_out
    int n = idx / (C_out * L_out);
    int remaining = idx % (C_out * L_out);
    int c_out = remaining / L_out;
    int l_out = remaining % L_out;

    // Calculate input window start
    int l_in_start = l_out * stride - padding;
    int l_in_end = l_in_start + kernel_size;

    // Apply pooling
    float sum = 0.0f;
    for (int l_in = l_in_start; l_in < l_in_end; ++l_in) {
        if (l_in < 0 || l_in >= L_in) continue;
        int input_idx = n * C_in * L_in + c_out * L_in + l_in;
        sum += input[input_idx];
    }

    // Apply pooling and output
    output[idx] = sum * pool_ratio;
}

torch::Tensor conv_transpose_pool_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    float pool_ratio
) {
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    
    int C_out = C_in;
    int L_out = (L_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    
    auto output = torch::empty({N, C_out, L_out}, input.options());
    
    int total_elements = N * C_out * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose_pool_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        N, C_in, L_in,
        C_out, L_out,
        kernel_size, stride, padding,
        output_padding, pool_ratio
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose_pool_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int output_padding, float pool_ratio);
"""

# Load the CUDA extension
conv_ext = load_inline(
    name='conv_ext',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose_pool_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_ext.conv_transpose_pool_cuda(
            x,
            self.conv1d.kernel_size[0],
            self.conv1d.stride[0],
            self.conv1d.padding[0],
            self.conv1d.output_padding[0],
            1.0 / self.conv1d.groups
        )