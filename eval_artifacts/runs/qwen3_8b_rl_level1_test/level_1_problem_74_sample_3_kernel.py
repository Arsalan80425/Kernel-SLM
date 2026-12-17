import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# CUDA kernel for fused ConvTranspose1d
source = """
#include <torch/extension.h>

__global__ void conv_transpose1d_kernel(
    const float* input, float* output,
    int B, int C, int L_in, int C_out, int L_out,
    int kernel_size, int stride, int padding, int dilation
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * C_out * L_out) return;

    // Decompose index into batch, output channel, output position
    int b = idx / (C_out * L_out);
    int remaining = idx % (C_out * L_out);
    int c_out = remaining / L_out;
    int l_out = remaining % L_out;

    // Calculate input window start and end
    int input_start = l_out - kernel_size + 1;
    input_start = fmax(input_start, 0);
    int input_end = l_out;
    input_end = fmin(input_end, L_in);

    // Calculate input window indices with dilation
    int input_window_start = input_start / dilation;
    int input_window_end = input_end / dilation;

    float sum = 0.0f;
    for (int c_in = 0; c_in < C; ++c_in) {
        for (int k = input_window_start; k <= input_window_end; ++k) {
            int input_idx = b * C * L_in + c_in * L_in + k;
            sum += input[input_idx] * (k >= input_window_start && k <= input_window_end);
        }
    }
    output[idx] = sum;
}

torch::Tensor conv_transpose1d_cuda(
    torch::Tensor input,
    int kernel_size,
    int stride,
    int padding,
    int dilation
) {
    int B = input.size(0);
    int C = input.size(1);
    int L_in = input.size(2);
    int L_out = (L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    
    auto output = torch::empty({B, C, L_out}, input.options());
    int total_elements = B * C * L_out;
    const int block_size = 256;
    int grid_size = (total_elements + block_size - 1) / block_size;
    
    conv_transpose1d_kernel<<<grid_size, block_size>>>(
        input.const_data_ptr<float>(),
        output.mutable_data_ptr<float>(),
        B, C, L_in, C, L_out,
        kernel_size, stride, padding, dilation
    );
    
    return output;
}
"""

cpp_src = """
torch::Tensor conv_transpose1d_cuda(torch::Tensor input, int kernel_size, int stride, int padding, int dilation);
"""

# Load the CUDA extension
conv_transpose1d = load_inline(
    name='conv_transpose1d',
    cpp_sources=cpp_src,
    cuda_sources=source,
    functions=['conv_transpose1d_cuda'],
    verbose=True
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super().__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return conv_transpose1d.conv_transpose1d_cuda(
            x,
            self.conv1d_transpose.kernel_size[0],
            self.conv1d_transpose.stride[0],
            self.conv1d_transpose.padding[0],
            self.conv1d_transpose.dilation[0]
        )